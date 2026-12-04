"""Wrapper contracts using a deterministic replacement for the TimesFM backend.

No model weights, network access or GPU are required. These tests cover API
compatibility, batching, quantile layout and forecast cutoffs; they do not
assess the pretrained model's accuracy or benchmark metric formulas.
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


class FakeForecaster:
    """Encode channel history, horizon position, and quantile in each output."""

    def __init__(self):
        self.calls = []
        self.configs = []

    def compile(self, config):
        self.configs.append(config)

    def forecast(self, horizon, inputs):
        self.calls.append([x.copy() for x in inputs])
        values = np.stack(
            [x[-1] + np.arange(horizon)[:, None] * 10 + np.arange(10) for x in inputs]
        )
        # Real TimesFM can mutate the supplied list to pad its final batch.
        inputs.append(np.zeros(3))
        return values[..., 5], values


@pytest.fixture
def solver(monkeypatch):
    fake_module = ModuleType("timesfm")
    fake_module.ForecastConfig = SimpleNamespace
    fake_module.TimesFM_2p5_200M_torch = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "timesfm", fake_module)
    path = Path(__file__).resolve().parents[2] / "solvers" / "timesfm25.py"
    spec = importlib.util.spec_from_file_location("_timesfm25_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    defaults = {key: values[0] for key, values in module.Solver.parameters.items()}
    instance = module.Solver(**defaults)
    instance.model = FakeForecaster()
    return instance


def test_channel_order_and_quantiles(solver):
    inputs = [
        torch.tensor([[1.0, 2.0, 3.0], [101.0, 202.0, 303.0]]),
        torch.tensor([[4.0], [404.0]]),
    ]
    outputs = solver.forecast_batch(inputs, [], 3)
    assert [len(call) for call in solver.model.calls] == [4]
    assert [tuple(x.shape) for x in outputs] == [(3, 3, 9), (3, 1, 9)]
    assert solver.quantile_levels == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    for output, last_values in zip(outputs, ([101, 202, 303], [404])):
        expected = (
            np.asarray(last_values)[None, :, None]
            + np.arange(3)[:, None, None] * 10
            + np.arange(1, 10)[None, None, :]
        )
        np.testing.assert_array_equal(output.numpy(), expected)


def test_forecast_config(solver):
    solver.forecast_batch([torch.ones(40, 1), torch.ones(65, 2)], [], 24)
    (config,) = solver.model.configs
    # TimesFM rounds these up to the 32-step patch and the 128-step output.
    assert config.max_context == 65
    assert config.max_horizon == 24
    assert config.per_core_batch_size == 16
    assert config.use_continuous_quantile_head
    assert config.normalize_inputs and config.fix_quantile_crossing
    assert config.infer_is_positive and config.force_flip_invariance


def test_context_truncation_without_mutation(solver):
    solver.context_length = 32
    history = torch.arange(80, dtype=torch.float32)[:, None]
    original = history.clone()
    outputs = solver.forecast_batch([history], [], 2)
    np.testing.assert_array_equal(solver.model.calls[0][0], np.arange(48, 80))
    assert solver.model.configs[0].max_context == 32
    assert outputs[0].shape == (2, 1, 9)
    assert torch.equal(history, original)


def test_leading_missing_values_are_dropped_before_truncation(solver):
    solver.context_length = 4
    history = torch.tensor([[np.nan], [np.nan], [1.0], [2.0], [np.nan], [3.0]])
    solver.forecast_batch([history], [], 2)
    np.testing.assert_array_equal(solver.model.calls[0][0], [1.0, 2.0, np.nan, 3.0])


def test_model_loading_uses_one_device_and_no_torch_compile(solver, monkeypatch):
    backend = SimpleNamespace(model=SimpleNamespace(device_count=8))
    loader = Mock(return_value=backend)
    monkeypatch.setitem(
        solver.load_model.__globals__,
        "TimesFM_2p5_200M_torch",
        SimpleNamespace(from_pretrained=loader),
    )
    assert solver.load_model("cuda", torch.bfloat16) is backend
    loader.assert_called_once_with(
        solver.checkpoint, revision=solver.revision, torch_compile=False
    )
    assert backend.model.device_count == 1


@pytest.mark.parametrize(
    "task", ["classification", "anomaly_detection", "event_detection"]
)
def test_unsupported_tasks(solver, task):
    assert task not in solver.supported_tasks


@pytest.mark.parametrize(
    "history",
    [
        np.empty((0, 1)),
        np.empty((3, 0)),
        [[float("inf")]],
        [[float("-inf")]],
        [[float("nan")]],
        [[1.0, float("nan")], [2.0, float("nan")]],
    ],
)
def test_invalid_histories_fail_before_prediction(solver, history):
    with pytest.raises(ValueError, match="history"):
        solver.forecast_batch([torch.tensor(history, dtype=torch.float32)], [], 2)
    assert not solver.model.calls


def test_missing_history_is_checked_after_lookback_truncation(solver):
    solver.context_length = 32
    history = torch.tensor([1.0] + [float("nan")] * 32)[:, None]
    with pytest.raises(ValueError, match="all-missing channel"):
        solver.forecast_batch([history], [], 2)
    assert not solver.model.calls


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_predictions_fail(solver, monkeypatch, value):
    bad = np.full((1, 2, 10), value)
    monkeypatch.setattr(solver.model, "forecast", lambda **kwargs: (None, bad))
    with pytest.raises(ValueError, match="non-finite"):
        solver.forecast_batch([torch.ones(4, 1)], [], 2)


def test_future_changes_do_not_affect_either_cutoff(solver):
    from benchmark_utils.inputs import ForecastInput

    solver.task = "forecasting"
    solver.meta = {"prediction_length": 3}
    solver.run(None)
    adapter = solver.get_result()["model"]
    series = np.arange(900, dtype=np.float32)[:, None]
    cutoffs = [20, 700]
    baseline = adapter.predict(ForecastInput(x=[series], cutoff_indexes=[cutoffs]))
    for position, cutoff in enumerate(cutoffs):
        changed = series.copy()
        changed[cutoff:] = -999
        output = adapter.predict(ForecastInput(x=[changed], cutoff_indexes=[cutoffs]))
        np.testing.assert_array_equal(
            output.quantiles[0][position], baseline.quantiles[0][position]
        )
    assert [len(x) for x in solver.model.calls[0]] == cutoffs
