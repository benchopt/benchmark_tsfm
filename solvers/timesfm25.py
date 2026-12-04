"""TimesFM 2.5 zero-shot forecasting with independent target channels.

Weights are loaded in set_objective (untimed); no training is performed.
Each target channel is forecast independently and covariates are not used.
Leading missing values are dropped before a channel is truncated to
context_length; TimesFM pads it and interpolates the remaining gaps. Empty
histories, infinite values and all-missing channels are rejected.
Classification and detection tasks are unsupported.

Reference: https://github.com/google-research/timesfm
"""

import numpy as np
import torch
from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class Solver(BaseTSFMSolver):
    """TimesFM 2.5 with float32 inference and the GIFT-Eval inference profile.

    context_length is the maximum lookback. Each forecast_batch call sizes the
    model buffer to its longest history, rounded up to the 32-step patch, so
    batch composition can slightly affect forecasts. The continuous quantile
    head supports horizons up to 1024; use_continuous_quantile_head=False
    selects autoregressive quantiles for longer horizons. Lookback plus
    horizon, rounded up to 128, must not exceed 16384: TimesFM raises
    otherwise. The default lookback fits every horizon up to 1024.
    """

    name = "TimesFM-2.5"
    requirements = ["pip::timesfm[torch]==2.0.2"]

    parameters = {
        "checkpoint": ["google/timesfm-2.5-200m-pytorch"],
        "revision": [None],
        "context_length": [15360],
        "batch_size": [16],
        "use_continuous_quantile_head": [True],
    }

    test_config = {"context_length": 64, "batch_size": 1}

    @property
    def supported_tasks(self):
        return {"forecasting"}

    @property
    def model_id(self):
        return f"{self.checkpoint}@{self.revision}"

    def load_model(self, device, dtype):
        # TimesFM picks cuda:0 or CPU itself and runs in float32.
        model = TimesFM_2p5_200M_torch.from_pretrained(
            self.checkpoint, revision=self.revision, torch_compile=False
        )
        # Inference runs on one device; otherwise TimesFM pads every batch to
        # batch_size * torch.cuda.device_count() inputs.
        model.model.device_count = 1
        return model

    @property
    def quantile_levels(self):
        return CANONICAL_QUANTILE_LEVELS

    def forecast_batch(self, inputs, covariates, prediction_length):
        """Return one (horizon, channels, 9 quantiles) tensor per input history.

        Channels are flattened for univariate inference, then restored. The
        TimesFM mean (component 0) is discarded; components 1 through 9 are
        quantiles 0.1 through 0.9.
        """
        channels, channel_counts = [], []
        for inp in inputs:
            x = inp.numpy()
            if not x.size or np.isinf(x).any():
                raise ValueError("TimesFM history is empty or contains Inf")
            channel_counts.append(x.shape[1])
            for col in x.T:
                col = col[np.argmax(~np.isnan(col)) :][-self.context_length :]
                if np.isnan(col).all():
                    raise ValueError("TimesFM history has an all-missing channel")
                channels.append(col)

        if not channels:
            return []

        # TimesFM rounds max_context up to 32 and max_horizon up to 128.
        self.model.compile(
            ForecastConfig(
                max_context=max(len(c) for c in channels),
                max_horizon=prediction_length,
                per_core_batch_size=self.batch_size,
                normalize_inputs=True,
                use_continuous_quantile_head=self.use_continuous_quantile_head,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        _, quantiles = self.model.forecast(horizon=prediction_length, inputs=channels)
        quantiles = np.asarray(quantiles)[..., 1:]  # (total_channels, H, 9)
        if not np.isfinite(quantiles).all():
            raise ValueError("TimesFM produced non-finite quantile forecasts")
        return [
            torch.from_numpy(f.transpose(1, 0, 2).copy())  # (H, C, Q)
            for f in np.split(quantiles, np.cumsum(channel_counts)[:-1])
        ]
