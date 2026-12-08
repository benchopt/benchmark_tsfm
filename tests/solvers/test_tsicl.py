"""Tests for the TS-ICL solver wiring (no model download required)."""

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("tsicl")

from benchopt.benchmark import Benchmark  # noqa: E402

from benchmark_utils.covariates import Covariates  # noqa: E402
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS  # noqa: E402

(Solver,) = Benchmark(Path(__file__).parents[2]).check_solver_patterns(
    ["ts-icl"], class_only=True
)


class _StubModel:
    """Record the forecast items and return quantiles (C, H, Q) per item."""

    max_context_length = 8

    def __init__(self):
        self.items = []
        self.classify_calls = []

    def forecast(self, items, prediction_length, quantile_levels, device, **kw):
        assert kw["squeeze_output"] is False
        self.items = items
        q = np.asarray(quantile_levels)
        return None, [
            torch.from_numpy(np.tile(q, (it["target"].shape[1], prediction_length, 1)))
            for it in items
        ]

    def classify(self, X_train, y_train, X_test, **kw):
        self.classify_calls.append((X_train, X_test, kw))
        return np.full(len(X_test), y_train[0])


def _solver():
    solver = object.__new__(Solver)
    solver.model = _StubModel()
    solver.device = "cpu"
    return solver


def test_model_id_and_tasks():
    solver = Solver.get_instance()
    assert solver.model_id == "TS-ICL-v1"
    assert solver.supported_tasks == {"forecasting", "classification"}


def test_forecast_shape_context_cut_and_nan_channel():
    solver = _solver()
    inp = torch.arange(20.0).reshape(10, 2)
    inp[:, 1] = torch.nan
    out = solver.forecast_batch([inp], [Covariates()], prediction_length=3)
    assert out[0].shape == (3, 2, len(CANONICAL_QUANTILE_LEVELS))
    np.testing.assert_allclose(out[0][0, 0], CANONICAL_QUANTILE_LEVELS)
    (item,) = solver.model.items
    assert item["target"].shape == (8, 2)  # cut to max_context_length
    assert (item["target"][:, 1] == 0).all()  # unobserved channel set to 0
    assert torch.isnan(inp[:, 1]).all()  # the input is left untouched
    assert set(item) == {"target"}  # TS-ICL rejects empty covariate dicts


def test_covariate_routing():
    solver = _solver()
    inp = torch.zeros(10, 1)
    hist = np.arange(20.0).reshape(10, 2)
    future = np.arange(26.0).reshape(13, 2)  # history + 3 horizon steps
    cov = Covariates(
        hist_covars=[hist],
        future_covars=[future],
        hist_categorical=np.array([False, True]),
        future_categorical=np.array([False, False]),
    )
    solver.forecast_batch([inp], [cov], prediction_length=3)
    (item,) = solver.model.items
    past, fut = item["past_covariates"], item["future_covariates"]
    assert set(past) == {"hist_0", "future_0", "future_1"}  # categorical dropped
    np.testing.assert_array_equal(past["hist_0"], hist[-8:, 0])
    np.testing.assert_array_equal(past["future_1"], future[2:10, 1])
    assert set(fut) == {"future_0", "future_1"}
    np.testing.assert_array_equal(fut["future_0"], future[10:, 0])


def test_classifier_inputs():
    solver = _solver()
    solver.X_train = [np.arange(4.0)[:, None], np.arange(6.0)[:, None]]
    solver.y_train = np.array([2, 0])
    adapter = solver.build_adapter("classification", solver.model)
    assert adapter.predict([np.ones((5, 1))]).tolist() == [2]
    X_train, X_test, kw = solver.model.classify_calls[0]
    assert [x.shape for x in X_train] == [(4,), (6,)]  # univariate as 1-D
    assert kw["variant"] == "combined"
    solver.X_train = [np.zeros((5, 3)), np.zeros((7, 3))]
    adapter = solver.build_adapter("classification", solver.model)
    adapter.predict([np.ones((4, 3))])
    X_train, X_test, _ = solver.model.classify_calls[-1]
    # multivariate as (C, T), resampled to the longest training length
    assert [x.shape for x in X_train + X_test] == [(3, 7)] * 3
