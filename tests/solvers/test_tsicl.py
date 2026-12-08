"""Tests for the TS-ICL solver wiring (no model download required)."""

from pathlib import Path
from types import SimpleNamespace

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

    def __init__(self):
        self.items = []
        self.feature_calls = []

    def forecast(self, items, prediction_length, quantile_levels, device, **kw):
        assert kw["squeeze_output"] is False
        self.items = items
        q = np.asarray(quantile_levels)
        return None, [
            torch.from_numpy(np.tile(q, (it["target"].shape[1], prediction_length, 1)))
            for it in items
        ]

    def extract_features(self, X, **kw):
        self.feature_calls.append((X.shape, kw))
        return SimpleNamespace(blocks={"LAST": np.ones((len(X), X.shape[1], 512))})


def _solver():
    solver = object.__new__(Solver)
    solver.model = _StubModel()
    solver.device = "cpu"
    return solver


def test_model_id_and_tasks():
    solver = Solver.get_instance()
    assert solver.model_id == "TS-ICL-v2"
    assert solver.supported_tasks == {"forecasting", "classification"}


def test_forecast_shape_and_nan_channel():
    solver = _solver()
    inp = torch.arange(20.0).reshape(10, 2)
    inp[:, 1] = torch.nan
    out = solver.forecast_batch([inp], [Covariates()], prediction_length=3)
    assert out[0].shape == (3, 2, len(CANONICAL_QUANTILE_LEVELS))
    np.testing.assert_allclose(out[0][0, 0], CANONICAL_QUANTILE_LEVELS)
    (item,) = solver.model.items
    assert item["target"].shape == (10, 2)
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
    np.testing.assert_array_equal(past["hist_0"], hist[:, 0])
    np.testing.assert_array_equal(past["future_1"], future[:10, 1])
    assert set(fut) == {"future_0", "future_1"}
    np.testing.assert_array_equal(fut["future_0"], future[10:, 0])


def test_embed_batch():
    solver = _solver()
    out = solver.embed_batch(
        [torch.zeros(10, 1), torch.zeros(12, 3), torch.zeros(10, 1)]
    )
    assert [tuple(e.shape) for e in out] == [(512,), (3 * 512,), (512,)]
    shapes = [shape for shape, _ in solver.model.feature_calls]
    assert sorted(shapes) == [(1, 3, 12), (2, 1, 10)]  # equal shapes batched, (B, C, T)
    assert {kw["multivariate"] for _, kw in solver.model.feature_calls} == {"ind"}
