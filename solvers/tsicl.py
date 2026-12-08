"""TS-ICL solver for the TSFM benchmark (local inference).

Directly supports:
  - forecasting : zero-shot via ``TSICL.forecast``
  - classification : ``TSICL.classify``, a kernel ridge on the frozen imputer's
    pooled hidden states (the ``combined`` variant, without MiniRocket)

Each ``forecast_batch`` call goes to the model at once: TS-ICL groups series
by length and sizes its batches on a token budget. Covariates go with their
target as in TS-ICL's fev-bench script; categorical ones are dropped, as that
script drops non-numeric columns. Multivariate targets are forecast channel by
channel.

References
----------
    https://github.com/EDF-Lab/ts-icl
"""

import sys

import numpy as np
import torch
from einops import rearrange
from tsicl import TSICL

from benchmark_utils.adapters.base import BaseTSFMAdapter
from benchmark_utils.base_solver import BaseTSFMSolver, to_length
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class _TSICLClassifier(BaseTSFMAdapter):
    """TS-ICL's in-context classifier, with the training set kept as context."""

    def __init__(self, model, X_train, y_train, device):
        self.model = model
        self.length = max(len(x) for x in X_train)
        self.X_train = self._series(X_train)
        self.y_train = np.asarray(y_train)
        self.device = device

    def predict(self, x):
        return self.model.classify(
            self.X_train,
            self.y_train,
            self._series(x),
            variant="combined",
            device=torch.device(self.device),
        )

    def _series(self, X):
        """``(T_i, C)`` series to TS-ICL's 1-D ``(T_i,)`` or ``(C, T)`` arrays.

        TS-ICL needs one ``(C, T)`` shape for multivariate series, so these are
        resampled to the longest training length.
        """
        series = [np.asarray(s, dtype=np.float32).reshape(len(s), -1) for s in X]
        if series[0].shape[1] == 1:
            return [s[:, 0] for s in series]
        return [to_length(s, self.length).T for s in series]


class Solver(BaseTSFMSolver):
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

    requirements = [
        "pip::tsicl @ git+https://github.com/EDF-Lab/ts-icl.git"
        "@8d50ddb909d024adcb5cd949d8b38be8ce1f8f15",
        "pip::einops",
    ]

    parameters = {
        "version": ["v1"],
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
        cap = self.model.max_context_length
        items = []
        for inp, cov in zip(inputs, covariates):
            # TS-ICL reads the last max_context_length steps of every channel.
            target = inp[-cap:].float().numpy().copy()
            # A channel without any observation would make the series all NaN.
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
                    past[f"{kind}_{j}"] = col[: len(inp)][-cap:]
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

    def build_adapter(self, task, model):
        if task == "classification":
            return _TSICLClassifier(model, self.X_train, self.y_train, self.device)
        return super().build_adapter(task, model)
