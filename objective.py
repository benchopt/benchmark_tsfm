"""
Unified objective for the TSFM benchmark.

Supports three tasks — forecasting, classification, anomaly detection —
dispatched via the ``task`` field provided by each dataset.

Data contract
-------------
All datasets must return (via ``get_data``):

    X_train : List[np.ndarray (T_i, C)]   training time series
    y_train : array-like or None          task-specific (see below)
    X_test  : List[np.ndarray]            test data (shape depends on task)
    y_test  : array-like                  task-specific (see below)
    task    : str  one of {"forecasting", "classification",
                            "anomaly_detection", "event_detection"}
    metrics : List[str]  names from benchmark_utils.metrics.ALL_METRICS

Task-specific shapes
--------------------
forecasting        y_train        None — solvers carve fine-tuning
                                  windows out of X_train themselves
                   X_test         List[(T_i, C)]  full series — adapter uses
                                                  ``x[:cutoff]`` as history
                   cutoff_indexes List[List[int]] jagged per-series cutoffs
                   y_test         List[(n_cutoffs, H, C)]
                   covariates     Covariates      dataclass with
                                                  static / hist / future
                                                  covariate lists
                   extra          prediction_length (int), freq (str) —
                                                  the solver reads these
                                                  from the objective once
                                                  and wires them into the
                                                  adapter
classification     y_train  (N,) int
                   y_test   (M,) int
                   extra    n_classes (int)
anomaly_detection  y_train  None
                   y_test   List[(T_j,)] int  point-level binary labels
event_detection    y_train  List[(N_i, 2+K)] float  object-detection boxes
                   y_test   List[(N_j, 2+K)] float  object-detection boxes
                   extra    n_classes (int)

Solver contract
---------------
``Solver.get_result()`` must return ``{"model": adapter}`` where ``adapter``
is a fitted :class:`~benchmark_utils.adapters.base.BaseTSFMAdapter`.
See that module for per-task predict signatures.
"""

import time
from typing import Any

import numpy as np
from benchopt import BaseObjective

from benchmark_utils.metrics import (  # noqa: F401  (re-exported)
    ALL_METRICS,
    HIGHER_IS_BETTER,
    is_higher_better,
    windows_valid_mask,
)


class Objective(BaseObjective):
    name = "TSFM Benchmark"
    url = "https://github.com/benchopt/benchmark_tsfm"
    min_benchopt_version = "1.10.1"

    # Shared requirements across ALL solvers — solvers declare model-specific
    # extras in their own ``requirements`` list.
    requirements = ["pip::scikit-learn>=1.8", "pip::bencheval==0.1.0"]

    sampling_strategy = "run_once"

    # Minimal config for ``benchopt test``
    test_config = {
        "dataset": {
            "name": [
                "monash",
                "ucr",
                "yahoo",
                "mitdb",
                "dummy-classification",
                "dummy-eeg",
            ],
            "debug": True,
        }
    }

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------

    def set_data(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        task,
        metrics,
        cutoff_indexes=None,
        covariates=None,
        **meta,
    ):
        from benchmark_utils.covariates import Covariates

        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.cutoff_indexes = cutoff_indexes
        self.covariates = covariates if covariates is not None else Covariates()
        self.task = task
        self.metrics = metrics
        self.meta = meta  # freq, prediction_length, n_classes, …

    # ------------------------------------------------------------------
    # Passed to the solver
    # ------------------------------------------------------------------

    def get_objective(self):
        return dict(
            X_train=self.X_train,
            y_train=self.y_train,
            task=self.task,
            **self.meta,
        )

    # ------------------------------------------------------------------
    # Evaluation — objective calls adapter.predict(), not the solver
    # ------------------------------------------------------------------

    def evaluate_result(self, model):
        # The adapter predicts here, so the inference cost is timed here. The
        # forecasting leakage probe is left out of it.
        start = time.perf_counter()
        match self.task:
            case "forecasting":
                result = self._eval_forecasting(model)
            case "classification":
                result = self._eval_classification(model)
            case "anomaly_detection":
                result = self._eval_anomaly_detection(model)
            case "event_detection":
                result = self._eval_event_detection(model)
            case _:
                raise ValueError(f"Unknown task: {self.task!r}")
        result.setdefault("predict_time", time.perf_counter() - start)
        return result

    # --- forecasting ---------------------------------------------------

    def _eval_forecasting(self, model):
        from benchmark_utils.inputs import ForecastInput
        from benchmark_utils.leakage import detect_forecast_leakage

        # cutoff_indexes is Optional on the objective but always set for
        # forecasting datasets.
        assert self.cutoff_indexes is not None
        forecast_input = ForecastInput(
            x=self.X_test,
            cutoff_indexes=self.cutoff_indexes,
            covariates=self.covariates,
        )

        # Disqualify models that peek at the future target. A leakage-free
        # forecaster's output is invariant to changes beyond each cutoff;
        # any sensitivity to the future means the reported metrics would be
        # invalid, so we surface ``leakage=1`` and set every metric to +inf
        # (the worst value, since benchopt minimises).
        start = time.perf_counter()
        output = model.predict(forecast_input)
        predict_time = time.perf_counter() - start
        report = detect_forecast_leakage(model, forecast_input, baseline=output)
        if report.leaked:
            return {name: float("inf") for name in self.metrics} | {
                "value": float("inf"),
                "leakage": 1.0,
                "predict_time": predict_time,
            }

        forecast = output.flatten()  # (M, H, C, Q)

        # Concatenate per-series targets into a single (M, H, C) array, in the
        # same order the flattened forecast iterates (series-major, cutoff-minor).
        y_true = np.concatenate([np.asarray(yt) for yt in self.y_test], axis=0)

        # nan_mask carries the original NaN locations of imputed
        # targets: metrics score the valid points only.
        nan_masks = self.meta.get("nan_mask")
        valid_mask = None
        if nan_masks:
            valid_mask = windows_valid_mask(
                nan_masks, self.cutoff_indexes, y_true.shape
            )

        # Per-row history ``x[:cutoff]`` (views, no copy), aligned with the
        # rows of ``y_true``. Metrics that scale by each window's own
        # history (e.g. ``time_mase``) read it; the others ignore it.
        contexts = [
            np.asarray(series)[:cutoff]
            for series, cutoffs in zip(self.X_test, self.cutoff_indexes)
            for cutoff in cutoffs
        ]
        # Per-row (series index, window index counted from the series end,
        # 0 = last window). Metrics that score each window on its own
        # (e.g. ``fev_*``) group rows by it; the others ignore it.
        row_index = np.array(
            [
                (i, len(cutoffs) - 1 - rank)
                for i, cutoffs in enumerate(self.cutoff_indexes)
                for rank in np.argsort(cutoffs)
            ],
            dtype=np.int64,
        ).reshape(-1, 2)
        kwargs = dict(
            y_train=self.X_train,
            seasonality=self.meta.get("seasonality", 1),
            alpha=self.meta.get("mcis_alpha", 0.05),
            series_list=self.X_test,
            cutoff_indexes=self.cutoff_indexes,
            nan_masks=nan_masks,
            valid_mask=valid_mask,
            contexts=contexts,
            row_index=row_index,
        )
        result = {
            name: ALL_METRICS[name](y_true, forecast, **kwargs) for name in self.metrics
        }
        result["leakage"] = 0.0
        result["predict_time"] = predict_time
        # benchopt's stopping criterion monitors a single 'value' key; expose
        # the primary requested metric under that name (mirrors the leakage
        # path above, which sets value=inf as the worst possible score).
        result["value"] = result[self.metrics[0]]
        return result

    # --- classification ------------------------------------------------

    def _eval_classification(self, model):
        y_pred = np.asarray(model.predict(self.X_test))
        y_true = np.asarray(self.y_test)

        result = {}
        for name in self.metrics:
            result[name] = ALL_METRICS[name](y_true, y_pred)
        return result

    # --- event detection -----------------------------------------------

    def _eval_event_detection(self, model):
        # model.predict returns (N, 2+K) float array per series
        preds = [np.asarray(model.predict(x)) for x in self.X_test]

        result = {}
        for name in self.metrics:
            result[name] = ALL_METRICS[name](self.y_test, preds)
        return result

    # --- anomaly detection ---------------------------------------------

    def _eval_anomaly_detection(self, model):
        # model.predict returns (T_j,) float scores per series
        scores = [np.asarray(model.predict(x)) for x in self.X_test]

        result = {}
        for name in self.metrics:
            result[name] = ALL_METRICS[name](self.y_test, scores)
        return result

    # ------------------------------------------------------------------
    # benchopt helpers
    # ------------------------------------------------------------------

    def get_one_result(self):
        """Return a minimal valid result for benchopt's internal checks."""
        from benchmark_utils.adapters.base import BaseTSFMAdapter
        from benchmark_utils.outputs import ForecastOutput

        class _ConstantAdapter(BaseTSFMAdapter):
            def __init__(self, task, meta):
                self._task = task
                self._meta = meta

            def predict(self, x: Any):  # union not narrowable by self._task
                if self._task == "forecasting":
                    H = self._meta.get("prediction_length", 1)
                    qs = []
                    for series, cutoffs in zip(x.x, x.cutoff_indexes):
                        C = series.shape[1] if series.ndim == 2 else 1
                        qs.append(np.zeros((len(cutoffs), H, C, 1), dtype=np.float32))
                    return ForecastOutput(quantiles=qs, quantile_levels=(0.5,))
                elif self._task == "classification":
                    return np.zeros(len(x), dtype=np.int64)
                elif self._task == "anomaly_detection":
                    return np.zeros(x.shape[0], dtype=np.float32)
                elif self._task == "event_detection":
                    return np.zeros((0, 2 + self._meta.get("n_classes", 1)))

        return {"model": _ConstantAdapter(self.task, self.meta)}
