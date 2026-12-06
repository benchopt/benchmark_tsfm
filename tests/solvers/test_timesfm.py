"""Wrapper contracts using deterministic replacements for the TimesFM backends.

No model weights, network access or GPU are required. These tests cover API
compatibility, batching, quantile layout and forecast cutoffs for TimesFM 2.5
and 3.0; they do not assess the pretrained models' accuracy.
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

VERSIONS = ["2.5", "3.0"]


def encode(last, horizon, quantiles):
    """Fake forecast: last value + 10 * horizon step + quantile index."""
    return last[:, None, None] + np.arange(horizon)[:, None] * 10 + quantiles


class Fake2p5:
    """TimesFM 2.5 backend: univariate inputs, mean + 9 quantiles."""

    def __init__(self):
        self.calls, self.configs = [], []

    def compile(self, config):
        self.configs.append(config)

    def forecast(self, horizon, inputs):
        self.calls.append([x.copy() for x in inputs])
        values = encode(np.array([x[-1] for x in inputs]), horizon, np.arange(10))
        # Real TimesFM can mutate the supplied list to pad its final batch.
        inputs.append(np.zeros(3))
        return values[..., 5], values


class Fake3p0:
    """TimesFM 3.0 backend: (channels, time) contexts, 9 quantiles."""

    def __init__(self):
        self.calls = []

    def predict_batch(self, contexts, horizon, univariate):
        self.calls.append(([c.copy() for c in contexts], univariate))
        for ctx in contexts:
            if not univariate:
                assert len(ctx) == len(contexts[0])  # Upstream requirement.
            yield SimpleNamespace(
                quantiles=encode(ctx[:, -1], horizon, np.arange(1, 10))
            )


@pytest.fixture
def make_solver(monkeypatch):
    for name, attrs in [
        ("timesfm", ["ForecastConfig", "TimesFM_2p5_200M_torch"]),
        ("timesfm3", ["TimesFM3Evaluator"]),
    ]:
        module = ModuleType(name)
        for attr in attrs:
            setattr(module, attr, SimpleNamespace)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[2] / "solvers" / "timesfm.py"
    spec = importlib.util.spec_from_file_location("_timesfm_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parameters = module.Solver.parameters
    checkpoints = dict(parameters["version, checkpoint"])
    defaults = {k: v[0] for k, v in parameters.items() if "," not in k}

    def make(version):
        solver = module.Solver(
            version=version, checkpoint=checkpoints[version], **defaults
        )
        solver.model = Fake3p0() if version == "3.0" else Fake2p5()
        return solver

    return make


@pytest.fixture(params=VERSIONS)
def solver(request, make_solver):
    return make_solver(request.param)


def test_shapes_quantiles_and_channel_order(solver):
    inputs = [
        torch.tensor([[1.0, 2.0, 3.0], [101.0, 202.0, 303.0]]),
        torch.tensor([[4.0], [404.0]]),
        torch.tensor([[5.0, 6.0, 7.0], [505.0, 606.0, 707.0]]),
    ]
    outputs = solver.forecast_batch(inputs, [], 3)
    assert solver.quantile_levels == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    assert [tuple(x.shape) for x in outputs] == [(3, 3, 9), (3, 1, 9), (3, 3, 9)]
    for output, last in zip(outputs, ([101, 202, 303], [404], [505, 606, 707])):
        expected = encode(np.array(last), 3, np.arange(1, 10)).transpose(1, 0, 2)
        np.testing.assert_array_equal(output.numpy(), expected)


def test_context_truncation_without_mutation(solver):
    solver.context_length = 32
    history = torch.arange(80, dtype=torch.float32)[:, None]
    original = history.clone()
    solver.forecast_batch([history], [], 2)
    call = solver.model.calls[0]
    sent = call[0] if solver.version == "2.5" else call[0][0][0]
    np.testing.assert_array_equal(sent, np.arange(48, 80))
    assert torch.equal(history, original)


@pytest.mark.parametrize(
    "history", [np.empty((0, 1)), np.empty((3, 0)), [[np.inf]], [[-np.inf]]]
)
def test_invalid_histories_fail_before_prediction(solver, history):
    with pytest.raises(ValueError, match="history"):
        solver.forecast_batch([torch.tensor(history, dtype=torch.float32)], [], 2)
    assert not solver.model.calls


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_predictions_fail(solver, monkeypatch, value):
    if solver.version == "3.0":
        output = SimpleNamespace(quantiles=np.full((1, 2, 9), value))
        monkeypatch.setattr(solver.model, "predict_batch", lambda *a, **k: [output])
    else:
        bad = np.full((1, 2, 10), value)
        monkeypatch.setattr(solver.model, "forecast", lambda **k: (None, bad))
    with pytest.raises(ValueError, match="non-finite"):
        solver.forecast_batch([torch.ones(4, 1)], [], 2)


def test_future_changes_do_not_affect_any_cutoff(solver):
    from benchmark_utils.inputs import ForecastInput

    solver.task = "forecasting"
    solver.meta = {"prediction_length": 3}
    solver.run(None)
    adapter = solver.get_result()["model"]
    series = np.arange(1800, dtype=np.float32).reshape(900, 2)
    cutoffs = [20, 700]
    baseline = adapter.predict(ForecastInput(x=[series], cutoff_indexes=[cutoffs]))
    assert baseline.quantiles[0].shape == (2, 3, 2, 9)
    for position, cutoff in enumerate(cutoffs):
        changed = series.copy()
        changed[cutoff:] = -999
        output = adapter.predict(ForecastInput(x=[changed], cutoff_indexes=[cutoffs]))
        np.testing.assert_array_equal(
            output.quantiles[0][position], baseline.quantiles[0][position]
        )


@pytest.mark.parametrize(
    "task", ["classification", "anomaly_detection", "event_detection"]
)
def test_unsupported_tasks(solver, task):
    assert task not in solver.supported_tasks


def test_unknown_version_fails(make_solver):
    solver = make_solver("2.5")
    solver.version = "1.0"
    with pytest.raises(ValueError, match="Unsupported TimesFM version"):
        solver.load_model("cpu", torch.float32)
    with pytest.raises(ValueError, match="Unsupported TimesFM version"):
        solver.forecast_batch([torch.ones(4, 1)], [], 2)


# TimesFM 2.5


def test_2p5_loads_on_one_device_without_torch_compile(make_solver, monkeypatch):
    solver = make_solver("2.5")
    backend = SimpleNamespace(model=SimpleNamespace(device_count=8))
    loader = Mock(return_value=backend)
    monkeypatch.setitem(
        solver.load_model.__globals__,
        "TimesFM_2p5_200M_torch",
        SimpleNamespace(from_pretrained=loader),
    )
    assert solver.load_model("cuda", torch.bfloat16) is backend
    loader.assert_called_once_with(
        "google/timesfm-2.5-200m-pytorch", revision=None, torch_compile=False
    )
    assert backend.model.device_count == 1


def test_2p5_forecast_config(make_solver):
    solver = make_solver("2.5")
    solver.forecast_batch([torch.ones(40, 1), torch.ones(65, 2)], [], 24)
    (config,) = solver.model.configs
    # TimesFM rounds these up to the 32-step patch and the 128-step output.
    assert config.max_context == 65
    assert config.max_horizon == 24
    assert config.per_core_batch_size == 16
    assert config.use_continuous_quantile_head
    assert config.normalize_inputs and config.fix_quantile_crossing
    assert config.infer_is_positive and config.force_flip_invariance


def test_2p5_drops_leading_missing_values_before_truncation(make_solver):
    solver = make_solver("2.5")
    solver.context_length = 4
    history = torch.tensor([[np.nan], [np.nan], [1.0], [2.0], [np.nan], [3.0]])
    solver.forecast_batch([history], [], 2)
    np.testing.assert_array_equal(solver.model.calls[0][0], [1.0, 2.0, np.nan, 3.0])


@pytest.mark.parametrize(
    "history,context_length",
    [
        ([[np.nan]], 32),
        ([[1.0, np.nan], [2.0, np.nan]], 32),
        ([[1.0]] + [[np.nan]] * 32, 32),  # All-missing after truncation.
    ],
)
def test_2p5_rejects_all_missing_channels(make_solver, history, context_length):
    solver = make_solver("2.5")
    solver.context_length = context_length
    with pytest.raises(ValueError, match="all-missing channel"):
        solver.forecast_batch([torch.tensor(history, dtype=torch.float32)], [], 2)
    assert not solver.model.calls


# TimesFM 3.0


def test_3p0_loading_arguments(make_solver, monkeypatch):
    solver = make_solver("3.0")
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
def test_3p0_channel_grouping(make_solver, univariate):
    solver = make_solver("3.0")
    solver.univariate = univariate
    inputs = [torch.ones(2, 2), torch.ones(2, 1), torch.ones(2, 2)]
    solver.forecast_batch(inputs, [], 3)
    calls = [[c.shape for c in contexts] for contexts, _ in solver.model.calls]
    if univariate:
        assert calls == [[(2, 2), (1, 2), (2, 2)]]
    else:  # Only series with equal channel counts are batched together.
        assert calls == [[(2, 2), (2, 2)], [(1, 2)]]
    assert all(flag == univariate for _, flag in solver.model.calls)
