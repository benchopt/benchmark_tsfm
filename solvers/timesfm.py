"""TimesFM 2.5 zero-shot forecasting with independent target channels.

Weights are loaded in set_objective (untimed); no training is performed.
The wrapper truncates histories and delegates padding and interpolation of
partially missing histories to TimesFM. Empty, all-missing, and infinite-valued
channels are rejected after truncation. Dataset loaders handle any benchmark
imputation policy; this solver does not fill missing values itself.

Each target channel is forecast independently. Covariates are not used.
Dataset splits, metric formulas and seasonal scaling belong to the benchmark,
not to this solver. Classification and detection tasks are unsupported.

Reference: https://github.com/google-research/timesfm
"""

import numpy as np
import torch
from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

from benchmark_utils.base_solver import BaseTSFMSolver


class Solver(BaseTSFMSolver):
    """TimesFM 2.5 with float32 inference and optional continuous quantiles.

    context_length is the maximum lookback: only the latest context_length
    real observations are retained from each history. Histories may have any
    positive length: a history of 65 observations is valid. Only the configured
    lookback limit must be a positive multiple of the 32-step input patch.

    prepared_context_length is the internal buffer length for one batch: the
    longest retained history, rounded up to a multiple of the 32-step patch.
    For histories of length 40 and 65, it is 96. TimesFM left-pads them with
    56 and 31 masked zeros respectively; these are not real observations.

    The continuous quantile head reserves 1024 forecast steps, even for a shorter
    requested horizon. Thus the default lookback is 15360 = 16384 - 1024.
    Horizons above 1024 require use_continuous_quantile_head=False, which selects
    autoregressive quantiles. In that mode the allocated horizon is rounded up
    to a multiple of 128. Configured lookback plus allocated horizon must not
    exceed 16384 in either mode.

    Normalization, positivity handling, flip averaging and quantile-crossing
    correction follow the GIFT-Eval inference profile. Adapting the buffer to
    each batch means batch size can affect forecasts. These settings alone do
    not reproduce an official evaluation's horizons, windows or metric rules.
    The checkpoint must use the TimesFM 2.5 architecture loaded below; changing
    its name does not add support for other TimesFM model versions; TimesFM
    3.0 has its own solver in timesfm3.py.
    """

    name = "TimesFM-2.5"
    requirements = ["pip::timesfm[torch]==3.0.2"]
    sampling_strategy = "run_once"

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

    def _validate_config(self, prediction_length):
        """Check capacity before loading weights or preparing inference buffers."""
        if self.context_length <= 0 or self.context_length % 32:
            raise ValueError("context_length must be a positive multiple of 32")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if prediction_length < 1:
            raise ValueError("prediction_length must be positive")
        allocated_horizon = (
            1024
            if self.use_continuous_quantile_head
            else ((prediction_length + 127) // 128) * 128
        )
        if self.context_length + allocated_horizon > 16384:
            raise ValueError("context_length + rounded horizon must not exceed 16384")
        if self.use_continuous_quantile_head and prediction_length > 1024:
            raise ValueError("continuous quantile head requires a horizon <= 1024")

    def skip(self, task, **meta):
        """Reject unsupported tasks or capacity settings using objective data.

        This data-based hook is accepted by Benchopt 1.10.1 and older releases.
        Do not forward its arguments to BaseTSFMSolver.skip: newer benchmark
        bases use skip(self), whereas earlier bases accept task metadata.
        """
        if task not in self.supported_tasks:
            return True, f"{self.name} solver does not support task={task!r}"
        try:
            self._validate_config(meta.get("prediction_length", 1))
        except ValueError as exc:
            return True, str(exc)
        return False, None

    def load_model(self, device, dtype):
        # This upstream API selects CUDA/CPU itself and forecasts in float32.
        model = TimesFM_2p5_200M_torch.from_pretrained(
            self.checkpoint, revision=self.revision, torch_compile=False
        )
        model.model.to(device=device, dtype=torch.float32).eval()
        return model

    def set_objective(self, X_train, y_train, task, **meta):
        """Reuse cached weights and prepare the requested forecast horizon."""
        horizon = meta.get("prediction_length", 1)
        self._validate_config(horizon)
        super().set_objective(X_train, y_train, task, **meta)
        self.dtype = torch.float32
        self._prepare_forecast(self.context_length, horizon)

    def _prepare_forecast(self, prepared_context_length, horizon):
        """Configure TimesFM's buffers; compile() here is not torch compilation."""
        self.model.compile(
            ForecastConfig(
                max_context=prepared_context_length,
                max_horizon=1024 if self.use_continuous_quantile_head else horizon,
                per_core_batch_size=self.batch_size,
                normalize_inputs=True,
                use_continuous_quantile_head=self.use_continuous_quantile_head,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )

    @property
    def quantile_levels(self):
        return tuple(q / 10 for q in range(1, 10))

    def forecast_batch(self, inputs, covariates, prediction_length):
        """Return one (horizon, channels, 9 quantiles) tensor per input history.

        The base adapter supplies histories cut off before their future targets.
        Flatten channels for univariate inference, then restore their original
        series/channel order. The upstream mean (component 0) is discarded;
        components 1 through 9 are quantiles 0.1 through 0.9.
        """
        self._validate_config(prediction_length)
        channels, channel_counts = [], []
        for inp in inputs:
            x = inp.detach().float().cpu().numpy()
            if x.ndim == 1:
                x = x[:, None]
            if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
                raise ValueError("TimesFM expects nonempty (time, channel) histories")
            x = x[-self.context_length :]
            if np.isinf(x).any() or np.isnan(x).all(axis=0).any():
                raise ValueError(
                    "TimesFM history contains Inf or an all-missing channel"
                )
            channel_counts.append(x.shape[1])
            channels.extend(x[:, c].copy() for c in range(x.shape[1]))

        if not channels:
            return []

        predictions = []
        for start in range(0, len(channels), self.batch_size):
            batch = channels[start : start + self.batch_size]
            n_channels = len(batch)  # Upstream may append padding inputs to batch.
            # Shared buffer size, distinct from the lookback limit above.
            # TimesFM adds masked padding; the histories stay unpadded here.
            longest_history_length = max(len(x) for x in batch)
            prepared_context_length = ((longest_history_length + 31) // 32) * 32
            self._prepare_forecast(
                min(self.context_length, prepared_context_length), prediction_length
            )
            _, quantiles = self.model.forecast(horizon=prediction_length, inputs=batch)
            quantiles = np.asarray(quantiles)
            expected = (n_channels, prediction_length, 10)
            if quantiles.shape != expected:
                raise ValueError(
                    f"TimesFM returned {quantiles.shape}; expected {expected}"
                )
            # Component 0 is the mean; components 1:10 are q0.1 through q0.9.
            quantiles = quantiles[..., 1:]
            if not np.isfinite(quantiles).all():
                raise ValueError("TimesFM produced non-finite quantile forecasts")
            predictions.append(quantiles)

        flat = np.concatenate(predictions, axis=0)  # (total_channels, H, Q)
        results, offset = [], 0
        for count in channel_counts:
            forecast = flat[offset : offset + count].transpose(1, 0, 2)
            results.append(torch.from_numpy(forecast.copy()).float())  # (H, C, Q)
            offset += count
        return results
