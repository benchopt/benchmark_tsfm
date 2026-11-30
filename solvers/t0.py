"""T0 solver for the TSFM benchmark (local inference).

Runs The Forecasting Company's open-weights T0 models
(https://huggingface.co/collections/theforecastingcompany/t0-model-family)
via the ``tfc-t0`` package.

Directly supports:
  - forecasting : zero-shot via ``T0Forecaster.predict``

Additionally provides, through the default adaptation strategies:
  - anomaly_detection : forecast-residual scores.

The package exposes no embedding API, so classification is skipped.

Each ``forecast_batch`` call is a single ``T0Forecaster.predict``:
``batch_series`` right-aligns the variable-length (series, cutoff)
histories and marks the left fill as padding, and its group ids keep
the variates of a multivariate series attending to one another.

References
----------
    https://github.com/theforecastingcompany/tfc-t0
"""

import torch
from einops import rearrange
from t0 import T0Forecaster, batch_series

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class Solver(BaseTSFMSolver):
    """T0 zero-shot forecasting solver.

    Parameters
    ----------
    checkpoint : str
        Hugging Face model id of the T0 checkpoint. All published ones
        work: ``theforecastingcompany/t0-gamma`` (default),
        ``theforecastingcompany/t0-beta`` and
        ``theforecastingcompany/t0-alpha``.
    context_length : int or None
        Keep only the most recent ``context_length`` steps of each
        history; ``None`` keeps the full history, as TFC's GIFT-Eval
        predictor does.
    recommended_settings : bool
        Enable the four ``predict`` adjustments TFC's published scores
        use (``trim_leading_missing``, ``symmetric_averaging``,
        ``clip_nonnegative``, ``snap_integers``). Each reads only the
        series' own history.
    inference_batch_size : int
        Maximum number of (series, cutoff) windows per forward pass.
    """

    name = "T0"

    # 0.6.0 is the first release that reads the config fields t0-gamma
    # needs; older releases load its weights and silently misuse them.
    requirements = ["pip::tfc-t0[torch]>=0.6.0", "pip::einops"]

    parameters = {
        "checkpoint": ["theforecastingcompany/t0-gamma"],
        "context_length": [None],
        "recommended_settings": [True],
        "inference_batch_size": [64],
    }

    @property
    def supported_tasks(self):
        return {"forecasting", "anomaly_detection"}

    @property
    def model_id(self):
        return self.checkpoint

    def load_model(self, device, dtype):
        # Kept in float32, as in the tfc-t0 examples (dtype is ignored).
        return T0Forecaster.from_pretrained(self.checkpoint).to(device).eval()

    @property
    def quantile_levels(self):
        # Within the trained range [0.1, 0.9]: interpolated, no tails.
        return CANONICAL_QUANTILE_LEVELS

    def forecast_batch(self, inputs, covariates, prediction_length):
        # inputs: list of (T, C) tensors; batch_series expects (C, T)
        contexts = [inp.T for inp in inputs]
        if self.context_length is not None:
            contexts = [c[:, -self.context_length :] for c in contexts]
        context, mask, group_ids = batch_series(contexts)
        with torch.inference_mode():
            out = self.model.predict(
                context,
                horizon=prediction_length,
                quantile_levels=self.quantile_levels,
                mask=mask,
                group_ids=group_ids,
                trim_leading_missing=self.recommended_settings,
                symmetric_averaging=self.recommended_settings,
                clip_nonnegative=self.recommended_settings,
                snap_integers=self.recommended_settings,
            )
        # out.quantiles: (sum C_i, H, Q), rows in input order
        rows = out.quantiles.float().cpu().split([c.shape[0] for c in contexts])
        return [rearrange(pred, "c h q -> h c q") for pred in rows]
