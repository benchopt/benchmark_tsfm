"""Chronos-2 and Chronos-3 solver for the TSFM benchmark (local inference).

``version`` selects the pipeline and its checkpoints. Both versions take the
same inputs and give the same embeddings; Chronos-3 reads up to 32768 steps.

Directly supports:
  - forecasting : zero-shot via ``predict_quantiles``

Additionally provides:
  - ``time_embed_batch``: encoder embeddings of the context patches, which the
    base solver mean-pools for classification.

Model loading is done in ``set_objective`` (untimed). Inference batches
(series, cutoff) pairs into ``predict_quantiles`` calls:
the pipeline accepts a list of variable-length inputs and applies
left-padding internally. Covariates go with their target as in fev-bench's
``predict_fev``, categories as strings.

References
----------
    https://github.com/amazon-science/chronos-forecasting
"""

import sys

import numpy as np
import torch
from chronos import Chronos2Pipeline, Chronos3Pipeline
from einops import rearrange

from benchmark_utils.base_solver import BaseTSFMSolver, embed_in_batches
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class Solver(BaseTSFMSolver):
    """Chronos-2 and Chronos-3 zero-shot solver.

    Parameters
    ----------
    version : {"2", "3"}
        Chronos generation.
    model_size : str
        Model variant: "tiny", "mini", "small", "base", "large" for Chronos-2,
        "small", "base", "large" for Chronos-3.
    cross_learning : bool
        Share information across the series of a batch.
    """

    name = "Chronos2"

    # Chronos-2 batches internally, so each call gets a whole window group.
    inference_batch_size = sys.maxsize
    batch_size = 100
    
    requirements = ["pip::chronos-forecasting>=3.0", "pip::einops"]

    parameters = {
        "version": ["2", "3"],
        "model_size": ["small"],
        "cross_learning": [True],
        "classifier": ["log_reg"],
        "penalty": ["l2"],
        "C": [1.0],
        "alpha": [1.0],
        "n_estimators": [100],
    }

    @property
    def supported_tasks(self):
        return {"forecasting", "classification", "anomaly_detection"}

    @property
    def model_id(self):
        if self.version == "3":
            return f"amazon/chronos-3-{self.model_size}"
        if self.model_size == "base":
            # Leaderboard checkpoint; no autogluon/chronos-2-base on HF.
            return "amazon/chronos-2"
        return f"autogluon/chronos-2-{self.model_size}"

    def load_model(self, device, dtype):
        if self.version == "3":
            # Without dtype, the pipeline keeps the float16 checkpoint on CUDA.
            return Chronos3Pipeline.from_pretrained(self.model_id, device_map=device)
        return Chronos2Pipeline.from_pretrained(
            self.model_id, device_map=device, dtype=dtype
        )

    @property
    def quantile_levels(self):
        # predict_quantiles slices the native grid, no interpolation.
        return CANONICAL_QUANTILE_LEVELS

    def forecast_batch(self, inputs, covariates, prediction_length):
        # inputs: list of (T, C) tensors; Chronos-2 expects (C, T)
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
