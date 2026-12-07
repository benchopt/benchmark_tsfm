"""T0 solver for the TSFM benchmark (local inference).

Runs The Forecasting Company's open-weights T0 models
(https://huggingface.co/collections/theforecastingcompany/t0-model-family)
via the ``tfc-t0`` package.

Directly supports:
  - forecasting : zero-shot via ``T0Forecaster.predict``

  - classification : ``time_embed_batch`` gives the transformer output over
    the context of each channel, which the base solver mean-pools into a
    linear probe

Additionally provides, through the default adaptation strategies:
  - anomaly_detection : forecast-residual scores.

Each ``forecast_batch`` call is a single ``T0Forecaster.predict`` over the
last 8192 steps, with TFC's four recommended adjustments. The channels of a
window are the variates of one series, with the known covariates over the
history and the horizon and the past-only ones over the history. Without
covariates, ``cross_learning`` forecasts the targets of a call jointly, as
variates of one series per block of ``CROSS_ROWS`` rows, as fev-bench's entry.

References
----------
    https://github.com/theforecastingcompany/tfc-t0
"""

import os

import numpy as np
import torch
from einops import rearrange
from t0 import MaskType, T0Forecaster, TimeSeries, VariateType

from benchmark_utils.base_solver import BaseTSFMSolver, embed_in_batches
from benchmark_utils.covariates import Covariates
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS

# Deterministic cuBLAS: integer snapping turns kernel noise into whole-unit flips.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


class Solver(BaseTSFMSolver):
    """T0 zero-shot forecasting solver.

    Parameters
    ----------
    version : {"gamma", "beta", "alpha"}
        T0 generation, the ``theforecastingcompany/t0-<version>`` checkpoint.
    cross_learning : bool
        Without covariates, forecast the targets of a call jointly. The base
        solver then gives each call one window per series.
    """

    name = "T0"

    # 0.6.0 is the first release that reads the config fields t0-gamma
    # needs; older releases load its weights and silently misuse them.
    requirements = ["pip::tfc-t0[torch]>=0.6.0", "pip::einops"]

    parameters = {
        "version": ["gamma"],
        "cross_learning": [True],
    }

    # Windows per forecast_batch call.
    inference_batch_size = 64
    CROSS_ROWS = 64
    # A longer history degrades the forecasts (fev epf_de).
    MAX_CONTEXT = 8192

    @property
    def supported_tasks(self):
        return {"forecasting", "anomaly_detection", "classification"}

    @property
    def model_id(self):
        return f"theforecastingcompany/t0-{self.version}"

    def load_model(self, device, dtype):
        # Kept in float32, as in the tfc-t0 examples (dtype is ignored).
        torch.use_deterministic_algorithms(True, warn_only=True)
        return T0Forecaster.from_pretrained(self.model_id).to(device).eval()

    @property
    def quantile_levels(self):
        # Within the trained range [0.1, 0.9]: interpolated, no tails.
        return CANONICAL_QUANTILE_LEVELS

    def time_embed_batch(self, inputs):
        """One (patches, C * D) array per (T, C) input."""
        # The transformer output is caught during a one-patch forecast; its last
        # patch is the forecast one, the others encode the context.
        captured = {}
        handle = self.model.transformer.register_forward_hook(
            lambda _, __, out: captured.update(h=out)
        )
        device = next(self.model.parameters()).device

        def embed(x):  # (B, T, C) -> B windows of (patches, C * D)
            x = x[:, -self.MAX_CONTEXT :]
            rows = rearrange(x, "b t c -> (b c) t")
            with torch.inference_mode():
                self.model.predict(rows.to(device), horizon=self.model.patch_size)
            h = captured["h"][:, :-1].float().cpu()
            return rearrange(h, "(b c) t d -> b t (c d)", b=len(x))

        try:
            return embed_in_batches(inputs, embed, self.inference_batch_size)
        finally:
            handle.remove()

    def forecast_batch(self, inputs, covariates, prediction_length):
        device = next(self.model.parameters()).device
        contexts = [inp.T.float()[:, -self.MAX_CONTEXT :] for inp in inputs]  # (C, T)
        # The channels of a window are one series, with the window's covariates.
        items = list(zip(contexts, covariates))
        has_cov = covariates[0].hist_covars is not None or (
            covariates[0].future_covars is not None
        )
        if self.cross_learning and not has_cov:
            rows = [row for ctx in contexts for row in ctx]
            items = []
            for start in range(0, len(rows), self.CROSS_ROWS):
                block = rows[start : start + self.CROSS_ROWS]
                width = max(len(r) for r in block)
                pad = torch.nn.functional.pad
                block = [pad(r, (width - len(r), 0), value=torch.nan) for r in block]
                items.append((torch.stack(block), Covariates()))
        model_input = TimeSeries.batch(
            [self._series(t, c, prediction_length) for t, c in items]
        ).to(device)
        with torch.inference_mode():
            out = self.model.predict(
                model_input,
                horizon=prediction_length,
                quantile_levels=self.quantile_levels,
                trim_leading_missing=True,
                symmetric_averaging=True,
                clip_nonnegative=True,
                snap_integers=True,
                context_length=model_input.seq_len - prediction_length,
            )
        # out.quantiles: (sum C_i, H, Q), the target rows in input order
        rows = out.quantiles.float().cpu().split([c.shape[0] for c in contexts])
        return [rearrange(pred, "c h q -> h c q") for pred in rows]

    @staticmethod
    def _series(target, cov, horizon):
        """One series: the (C, T) target rows with their covariates."""
        n_ctx = target.shape[-1]
        known = None
        if cov.future_covars is not None:
            rows = np.asarray(cov.future_covars[0], np.float32).T
            known = torch.from_numpy(
                np.ascontiguousarray(rows[:, -(n_ctx + horizon) :])
            )
        series = TimeSeries.from_array(
            target[None],
            future_covariates=None if known is None else known[None],
            horizon=horizon,
        )
        if cov.hist_covars is None:
            return series

        # Past-only rows are MISSING over the horizon and on their own gaps.
        values = np.asarray(cov.hist_covars[0], np.float32).T[:, -n_ctx:]
        width = series.seq_len
        hist = torch.zeros((len(values), width), dtype=torch.float32)
        hist[:, :n_ctx] = torch.from_numpy(np.nan_to_num(values, nan=0.0))
        mask = torch.full((len(values), width), MaskType.MISSING, dtype=torch.int8)
        mask[:, :n_ctx] = torch.where(
            torch.from_numpy(np.isnan(values)),
            torch.tensor(MaskType.MISSING, dtype=torch.int8),
            torch.tensor(MaskType.VALID, dtype=torch.int8),
        )
        return TimeSeries(
            variates=torch.cat([series.variates, hist]),
            mask=torch.cat([series.mask, mask]),
            group_ids=torch.cat(
                [series.group_ids, torch.zeros_like(mask, dtype=torch.long)]
            ),
            variate_type=torch.cat(
                [
                    series.variate_type,
                    torch.full_like(mask, VariateType.HISTORICAL, dtype=torch.long),
                ]
            ),
        )
