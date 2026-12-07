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

As fev-bench's T0 entry, each ``forecast_batch`` call is a single
``T0Forecaster.predict`` over the last 8192 steps, with TFC's four recommended
adjustments. Each target channel is its own series, with the known covariates
over the history and the horizon and the past-only ones over the history.
Without covariates, the targets of a call are forecast jointly, as variates
of one series per block of ``CROSS_ROWS`` rows (cross-learning).

References
----------
    https://github.com/theforecastingcompany/tfc-t0
"""

import os

import numpy as np
import torch
from einops import rearrange
from t0 import MaskType, T0Forecaster, TimeSeries, VariateType, batch_series

from benchmark_utils.base_solver import BaseTSFMSolver, embed_in_batches
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS

# Deterministic cuBLAS: integer snapping turns kernel noise into whole-unit flips.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


class Solver(BaseTSFMSolver):
    """T0 zero-shot forecasting solver.

    Parameters
    ----------
    checkpoint : str
        Hugging Face model id of the T0 checkpoint. All published ones
        work: ``theforecastingcompany/t0-gamma`` (default),
        ``theforecastingcompany/t0-beta`` and
        ``theforecastingcompany/t0-alpha``.
    """

    name = "T0"

    # 0.6.0 is the first release that reads the config fields t0-gamma
    # needs; older releases load its weights and silently misuse them.
    requirements = ["pip::tfc-t0[torch]>=0.6.0", "pip::einops"]

    parameters = {
        "checkpoint": ["theforecastingcompany/t0-gamma"],
    }

    # Windows per forecast_batch call; cross_learning makes the base solver
    # give each call one window per series.
    inference_batch_size = 64
    cross_learning = True
    CROSS_ROWS = 64
    # A longer history degrades the forecasts (fev epf_de).
    MAX_CONTEXT = 8192

    @property
    def supported_tasks(self):
        return {"forecasting", "anomaly_detection", "classification"}

    @property
    def model_id(self):
        return self.checkpoint

    def load_model(self, device, dtype):
        # Kept in float32, as in the tfc-t0 examples (dtype is ignored).
        torch.use_deterministic_algorithms(True, warn_only=True)
        return T0Forecaster.from_pretrained(self.checkpoint).to(device).eval()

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
        # One row per target channel, in the channel order of the windows.
        rows = [(i, row) for i, ctx in enumerate(contexts) for row in ctx]
        cov = covariates[0]
        if cov.hist_covars is not None or cov.future_covars is not None:
            model_input = TimeSeries.batch(
                [
                    self._series(r[None], covariates[i], prediction_length)
                    for i, r in rows
                ]
            ).to(device)
            kwargs = dict(context_length=model_input.seq_len - prediction_length)
        else:
            blocks = []
            for start in range(0, len(rows), self.CROSS_ROWS):
                block = [r for _, r in rows[start : start + self.CROSS_ROWS]]
                width = max(len(r) for r in block)
                pad = torch.nn.functional.pad
                blocks.append(
                    torch.stack(
                        [pad(r, (width - len(r), 0), value=torch.nan) for r in block]
                    )
                )
            context, mask, group_ids = batch_series(blocks)
            model_input = context.to(device)
            kwargs = dict(mask=mask.to(device), group_ids=group_ids.to(device))
        with torch.inference_mode():
            out = self.model.predict(
                model_input,
                horizon=prediction_length,
                quantile_levels=self.quantile_levels,
                trim_leading_missing=True,
                symmetric_averaging=True,
                clip_nonnegative=True,
                snap_integers=True,
                **kwargs,
            )
        # out.quantiles: (sum C_i, H, Q), the target rows in input order
        rows = out.quantiles.float().cpu().split([c.shape[0] for c in contexts])
        return [rearrange(pred, "c h q -> h c q") for pred in rows]

    @staticmethod
    def _series(target, cov, horizon):
        """One series: the (V, T) target rows with their covariates."""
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
