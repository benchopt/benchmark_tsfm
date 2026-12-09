"""What the Chronos-2 and Chronos-3 solvers share: both pipelines take the
same inputs and give the same embeddings."""

import sys

import numpy as np
import torch
from einops import rearrange

from benchmark_utils.base_solver import (
    BaseTSFMSolver,
    LinearProbeHead,
    embed_in_batches,
)
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class ChronosSolver(LinearProbeHead, BaseTSFMSolver):
    """Zero-shot forecasting through ``predict_quantiles`` and classification
    on the encoder embeddings of a Chronos pipeline (``self.model``).

    Inference batches (series, cutoff) pairs into ``predict_quantiles`` calls:
    the pipeline accepts a list of variable-length inputs and applies
    left-padding internally. Covariates go with their target as in fev-bench's
    ``predict_fev``, categories as strings.
    """

    # The pipeline batches internally, so each call gets a whole window group.
    inference_batch_size = sys.maxsize
    batch_size = 100

    requirements = ["pip::chronos-forecasting>=3.0", "pip::einops"]

    parameters = {
        "cross_learning": [True],
    }

    @property
    def supported_tasks(self):
        return {"forecasting", "classification", "anomaly_detection"}

    @property
    def quantile_levels(self):
        # predict_quantiles slices the native grid, no interpolation.
        return CANONICAL_QUANTILE_LEVELS

    def forecast_batch(self, inputs, covariates, prediction_length):
        return self._forecast(inputs, covariates, prediction_length)

    def _forecast(self, inputs, covariates, prediction_length):
        # inputs: list of (T, C) tensors; the pipeline expects (C, T)
        chrono_inputs = []
        for inp, cov in zip(inputs, covariates):
            past, future = {}, {}
            for kind, arrays, categorical in (
                ("hist", cov.hist_covars, cov.hist_categorical),
                ("future", cov.future_covars, cov.future_categorical),
            ):
                if arrays is None:
                    continue
                for j, col in enumerate(np.asarray(arrays[0]).T):
                    if categorical is not None and categorical[j]:
                        col = col.astype(str)
                    past[f"{kind}_{j}"] = col[: len(inp)]
                    if kind == "future":
                        future[f"{kind}_{j}"] = col[len(inp) :]
            chrono_inputs.append(
                {"target": inp.T, "past_covariates": past, "future_covariates": future}
            )
        while True:
            try:
                with torch.no_grad():
                    output, _ = self.model.predict_quantiles(
                        chrono_inputs,
                        prediction_length=prediction_length,
                        quantile_levels=list(self.quantile_levels),
                        batch_size=self.batch_size,
                        cross_learning=self.cross_learning,
                    )
                break
            except torch.OutOfMemoryError:
                # Halve the rows per forward pass; later calls keep the smaller size.
                if self.batch_size == 1:
                    raise
                torch.cuda.empty_cache()
                self.batch_size //= 2
        return [rearrange(pred, "c h q -> h c q") for pred in output]

    def time_embed_batch(self, inputs):
        """One (patches, C * D) array per (T, C) input."""

        def embed(x):  # (B, T, C) -> B windows of (patches, C * D)
            # Chronos treats NaN as missing, but +/-inf would make it all NaN.
            x = torch.where(torch.isfinite(x), x, torch.nan)
            with torch.no_grad():
                embeddings, _ = self.model.embed(x.transpose(1, 2))  # (C, P + 2, D)
            # The last two tokens are [REG] and the output patch.
            emb = torch.stack(list(embeddings))[:, :, :-2].float().cpu()
            return rearrange(emb, "b c p d -> b p (c d)")

        return embed_in_batches(inputs, embed, 256)
