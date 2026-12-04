"""TimesFM 3.0 zero-shot forecasting.

TimesFM 3.0 has its own model class and forecasting API, so it gets its own
wrapper; TimesFM 2.5 stays in ``timesfm.py``. Weights are loaded in
set_objective (untimed); no training is performed. Inference goes through
upstream's ``TimesFM3Evaluator``, which applies its benchmark defaults:
flip-symmetric averaging, non-negative clamping of non-negative histories and
sorted quantiles. Upstream also left-pads, trims leading missing values and
interpolates the remaining ones, so this wrapper only truncates histories.

With ``univariate=False`` (default) the channels of one series are forecast
jointly with variate attention; upstream splits series with more than 32
channels into chunks of 32. ``univariate=True`` forecasts each channel
independently, as the TimesFM 2.5 wrapper does. Covariates are not used.

Context is limited to 15360 steps. Decoding is single-pass and has no fixed
horizon limit. Classification and detection tasks are unsupported.

Older checkpoints (TimesFM 1.0 / 2.0) need ``timesfm<2``, which requires
Python < 3.12 and cannot be installed next to this package: unsupported.

Reference: https://github.com/google-research/timesfm
"""

import numpy as np
import torch
from timesfm3 import TimesFM3Evaluator

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class Solver(BaseTSFMSolver):
    name = "TimesFM-3.0"
    requirements = ["pip::timesfm[torch]>=3"]
    sampling_strategy = "run_once"

    parameters = {
        "checkpoint": ["google/timesfm-3.0-pytorch"],
        "revision": [None],
        "context_length": [15360],
        "batch_size": [16],
        "univariate": [False],
    }

    test_config = {"context_length": 64, "batch_size": 1}

    @property
    def supported_tasks(self):
        return {"forecasting"}

    @property
    def model_id(self):
        return f"{self.checkpoint}@{self.revision}"

    def load_model(self, device, dtype):
        # Upstream runs the model in float32 regardless of the requested dtype.
        return TimesFM3Evaluator.from_pretrained(
            self.checkpoint,
            device=device,
            revision=self.revision,
            per_core_batch_size=self.batch_size,
        )

    @property
    def quantile_levels(self):
        return CANONICAL_QUANTILE_LEVELS

    def forecast_batch(self, inputs, covariates, prediction_length):
        """Return one (horizon, channels, quantiles) tensor per input history."""
        # Upstream expects (channels, time) and batches only equal channel counts.
        contexts, groups = [], {}
        for i, inp in enumerate(inputs):
            x = inp.detach().float().cpu().numpy()
            if x.ndim not in (1, 2) or not x.size:
                raise ValueError("TimesFM expects nonempty (time, channel) histories")
            x = x.reshape(len(x), -1)[-self.context_length :].T
            contexts.append(x)
            groups.setdefault(0 if self.univariate else len(x), []).append(i)

        results = [None] * len(inputs)
        for idx in groups.values():
            outputs = self.model.predict_batch(
                [contexts[i] for i in idx],
                prediction_length,
                univariate=self.univariate,
            )
            for i, out in zip(idx, outputs):
                q = out.quantiles  # (channels, horizon, quantiles)
                expected = (
                    len(contexts[i]),
                    prediction_length,
                    len(self.quantile_levels),
                )
                if q.shape != expected:
                    raise ValueError(f"TimesFM returned {q.shape}; expected {expected}")
                if not np.isfinite(q).all():
                    raise ValueError("TimesFM produced non-finite quantile forecasts")
                results[i] = torch.from_numpy(q.transpose(1, 0, 2).copy()).float()
        return results
