"""TS-ICL solver for the TSFM benchmark (local inference).

Directly supports:
  - forecasting : zero-shot via ``TSICL.forecast``

Additionally provides:
  - ``embed_batch``: the context mean of the last hidden states of each
    channel, for the shared linear probe.

Covariates go with their target as in TS-ICL's fev-bench script; categorical
ones are dropped, as that script drops non-numeric columns.

References
----------
    https://github.com/EDF-Lab/ts-icl
"""

import sys

import numpy as np
import torch
from einops import rearrange
from tsicl import TSICL

from benchmark_utils.base_solver import (
    BaseTSFMSolver,
    LinearProbeHead,
    embed_in_batches,
)
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class Solver(LinearProbeHead, BaseTSFMSolver):
    """EDF TS-ICL zero-shot solver.

    Parameters
    ----------
    version : str
        Checkpoint ``tsicl-<version>.ckpt`` of the ``taharnbl/TS-ICL``
        Hugging Face repository.
    """

    name = "TS-ICL"

    # TS-ICL batches on its own token budget, so each call gets a whole group.
    inference_batch_size = sys.maxsize

    requirements = ["pip::tsicl>=0.3.0", "pip::einops"]

    parameters = {
        "version": ["v2"],
    }

    supported_tasks = {"forecasting", "classification"}
    quantile_levels = CANONICAL_QUANTILE_LEVELS

    @property
    def model_id(self):
        return f"TS-ICL-{self.version}"

    def load_model(self, device, dtype):
        # TS-ICL's default bfloat16 on CUDA nearly triples the MAE of GIFT-Eval
        # m4_hourly on a V100, so it runs in float32. The device is given per call.
        return TSICL(checkpoint_version=f"tsicl-{self.version}.ckpt", precision="fp32")

    def forecast_batch(self, inputs, covariates, prediction_length):
        items = []
        for inp, cov in zip(inputs, covariates):
            target = inp.float().numpy().copy()
            # TS-ICL rejects a channel without any observation.
            target[:, np.isnan(target).all(axis=0)] = 0.0
            past, future = {}, {}
            for kind, arrays, categorical in (
                ("hist", cov.hist_covars, cov.hist_categorical),
                ("future", cov.future_covars, cov.future_categorical),
            ):
                if arrays is None:
                    continue
                for j, col in enumerate(np.asarray(arrays[0], dtype=np.float32).T):
                    if categorical is not None and categorical[j]:
                        continue
                    past[f"{kind}_{j}"] = col[: len(inp)]
                    if kind == "future":
                        future[f"{kind}_{j}"] = col[len(inp) :]
            # TS-ICL rejects empty covariate dictionaries.
            items.append(
                {"target": target, "past_covariates": past, "future_covariates": future}
                if past
                else {"target": target}
            )
        _, quantiles = self.model.forecast(
            items,
            prediction_length=prediction_length,
            quantile_levels=list(self.quantile_levels),
            device=torch.device(self.device),
            squeeze_output=False,
        )
        return [rearrange(q, "c h q -> h c q") for q in quantiles]

    def embed_batch(self, inputs):
        """One (C * 512,) vector per (T, C) input."""

        def embed(x):  # (B, T, C) -> B vectors
            features = self.model.extract_features(
                x.transpose(1, 2).float().numpy(),
                multivariate="ind",  # one channel at a time, the same for any batch
                device=torch.device(self.device),
            )
            return torch.from_numpy(features.blocks["LAST"]).flatten(1)

        return embed_in_batches(inputs, embed, 256)
