"""TimesFM 3.0 wrapper contracts using a deterministic replacement backend.

No model weights, network access or GPU are required. These tests cover
loading arguments, channel grouping, output layout and forecast cutoffs; they
do not assess the pretrained model's accuracy.
"""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("benchopt")

QUANTILES = [q / 10 for q in range(1, 10)]


class FakeEvaluator:
    """Encode each channel's last value, horizon step and quantile index."""

    config = SimpleNamespace(quantiles=QUANTILES)

    def __init__(self):
        self.calls = []

    def predict_batch(self, contexts, horizon, univariate):
        self.calls.append(([c.copy() for c in contexts], univariate))
        for ctx in contexts:
            if not univariate:
                assert len(ctx) == len(contexts[0])  # Upstream requirement.
            q = ctx[:, -1, None, None] + np.arange(horizon)[:, None] * 10 + np.arange(9)
            yield SimpleNamespace(quantiles=q)


@pytest.fixture
def solver(monkeypatch):
    fake_module = ModuleType("timesfm3")
    fake_module.TimesFM3Evaluator = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "timesfm3", fake_module)
    path = Path(__file__).resolve().parents[2] / "solvers" / "timesfm3.py"
    spec = importlib.util.spec_from_file_location("_timesfm3_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    defaults = {key: values[0] for key, values in module.Solver.parameters.items()}
    instance = module.Solver(**defaults)
    instance.model = FakeEvaluator()
    return instance


def expected(last_values, horizon):
    return (
        np.asarray(last_values)[None, :, None]
        + np.arange(horizon)[:, None, None] * 10
        + np.arange(9)
    )


def test_loading_arguments(solver, monkeypatch):
    loader = Mock()
    monkeypatch.setitem(
        solver.load_model.__globals__,
        "TimesFM3Evaluator",
        SimpleNamespace(from_pretrained=loader),
    )
    assert solver.load_model("cpu", torch.bfloat16) is loader.return_value
    loader.assert_called_once_with(
        "google/timesfm-3.0-pytorch",
        device="cpu",
        revision=None,
        per_core_batch_size=16,
    )


@pytest.mark.parametrize("univariate", [False, True])
def test_shapes_quantiles_and_channel_grouping(solver, univariate):
    solver.univariate = univariate
    inputs = [
        torch.tensor([[1.0, 2.0], [11.0, 12.0]]),
        torch.tensor([3.0, 13.0]),
        torch.tensor([[4.0, 5.0], [14.0, 15.0]]),
    ]
    outputs = solver.forecast_batch(inputs, [], 3)
    assert solver.quantile_levels == tuple(QUANTILES)
    assert [tuple(x.shape) for x in outputs] == [(3, 2, 9), (3, 1, 9), (3, 2, 9)]
    for output, last in zip(outputs, ([11, 12], [13], [14, 15])):
        np.testing.assert_array_equal(output.numpy(), expected(last, 3))
    # Multivariate mode batches only series with equal channel counts.
    calls = [[c.shape for c in contexts] for contexts, _ in solver.model.calls]
    if univariate:
        assert calls == [[(2, 2), (1, 2), (2, 2)]]
    else:
        assert calls == [[(2, 2), (2, 2)], [(1, 2)]]
    assert all(flag == univariate for _, flag in solver.model.calls)


def test_context_truncation_without_mutation(solver):
    solver.context_length = 32
    history = torch.arange(80, dtype=torch.float32)
    original = history.clone()
    solver.forecast_batch([history], [], 2)
    np.testing.assert_array_equal(solver.model.calls[0][0][0], [np.arange(48, 80)])
    assert torch.equal(history, original)


@pytest.mark.parametrize("history", [[], np.empty((0, 2)), np.zeros((2, 2, 2))])
def test_invalid_histories_fail_before_prediction(solver, history):
    with pytest.raises(ValueError, match="histories"):
        solver.forecast_batch([torch.tensor(history)], [], 2)
    assert not solver.model.calls


@pytest.mark.parametrize("bad", [np.zeros((1, 2, 8)), np.full((1, 2, 9), np.nan)])
def test_invalid_predictions_fail(solver, monkeypatch, bad):
    monkeypatch.setattr(
        solver.model,
        "predict_batch",
        lambda *a, **k: iter([SimpleNamespace(quantiles=bad)]),
    )
    with pytest.raises(ValueError, match="returned|non-finite"):
        solver.forecast_batch([torch.ones(4, 1)], [], 2)


@pytest.mark.parametrize(
    "task", ["classification", "anomaly_detection", "event_detection"]
)
def test_unsupported_tasks(solver, task):
    assert task not in solver.supported_tasks


def test_future_changes_do_not_affect_any_cutoff(solver):
    from benchmark_utils.inputs import ForecastInput

    solver.task = "forecasting"
    solver.meta = {"prediction_length": 3}
    solver.run(None)
    adapter = solver.get_result()["model"]
    series = np.arange(60, dtype=np.float32).reshape(30, 2)
    cutoffs = [10, 20]
    baseline = adapter.predict(ForecastInput(x=[series], cutoff_indexes=[cutoffs]))
    assert baseline.quantiles[0].shape == (2, 3, 2, 9)
    for position, cutoff in enumerate(cutoffs):
        changed = series.copy()
        changed[cutoff:] = -999
        output = adapter.predict(ForecastInput(x=[changed], cutoff_indexes=[cutoffs]))
        np.testing.assert_array_equal(
            output.quantiles[0][position], baseline.quantiles[0][position]
        )
