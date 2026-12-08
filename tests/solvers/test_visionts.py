"""Wrapper contracts using deterministic replacements for the VisionTS models.

No model weights, network access or GPU are required. These tests cover
batching, context cutting, gap filling and the quantile layout of VisionTS and
VisionTS++; they do not assess the pretrained models' accuracy.
"""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("benchopt")


class FakeModel(torch.nn.Module):
    """Forecast = last value + 10 * horizon step (+ head index for ++)."""

    def __init__(self, quantile):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.quantile = quantile
        self.configs, self.calls = [], []

    def update_config(self, **config):
        self.configs.append(config)

    def forward(self, x, fp64=False):
        assert fp64 and x.shape[1] == self.configs[-1]["context_len"]
        self.calls.append(x.clone())
        steps = torch.arange(self.configs[-1]["pred_len"])[None, :, None] * 10
        median = x[:, -1:, :] + steps
        if not self.quantile:
            return median
        # Head order of VisionTS++: 0.1 to 0.4, then 0.6 to 0.9.
        return [median, [median + q for q in (-4, -3, -2, -1, 1, 2, 3, 4)]]


@pytest.fixture
def solver_module(monkeypatch):
    package = ModuleType("visionts")
    package.VisionTS = package.VisionTSpp = SimpleNamespace
    package.model = ModuleType("visionts.model")
    monkeypatch.setitem(sys.modules, "visionts", package)
    monkeypatch.setitem(sys.modules, "visionts.model", package.model)
    path = Path(__file__).resolve().parents[2] / "solvers" / "visionts.py"
    spec = importlib.util.spec_from_file_location("_visionts_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def make_solver(solver_module):
    def make(version, seasonality=1, **overrides):
        parameters = solver_module.Solver.parameters
        kwargs = {k: v[0] for k, v in parameters.items()} | overrides
        solver = solver_module.Solver(**kwargs | {"version": version})
        solver.model = FakeModel(quantile=version == "++")
        solver.meta = {"seasonality": seasonality}
        return solver

    return make


def test_numpy_is_given_to_the_upstream_module(solver_module):
    assert sys.modules["visionts.model"].np is np


def test_fill_missing(solver_module):
    nan = np.nan
    x = np.array([[nan, 1, nan], [2, nan, nan], [nan, nan, nan], [5, 4, nan]])
    filled = solver_module.fill_missing(x)
    expected = [[2, 1, 0], [2, 1, 0], [2, 1, 0], [5, 4, 0]]
    np.testing.assert_array_equal(filled, expected)
    assert filled.dtype == np.float32


@pytest.mark.parametrize("version, n_quantiles", [("1", 1), ("++", 9)])
def test_shapes_and_quantile_layout(make_solver, version, n_quantiles):
    solver = make_solver(version, multivariate=True)
    assert len(solver.quantile_levels) == n_quantiles
    inputs = [torch.rand(30, 2), torch.rand(20, 2), torch.rand(30, 2)]
    outputs = solver.forecast_batch(inputs, [None] * 3, prediction_length=4)
    for inp, out in zip(inputs, outputs):
        assert out.shape == (4, 2, n_quantiles)
        median = out[..., n_quantiles // 2]
        expected = inp[-1][None] + torch.arange(4)[:, None] * 10
        torch.testing.assert_close(median, expected)
        if n_quantiles == 9:
            offsets = out - median[..., None]
            torch.testing.assert_close(
                offsets, torch.arange(-4.0, 5.0).expand(4, 2, 9), atol=1e-4, rtol=0
            )
    # Images of equal shape share a forward pass: one image per channel for
    # VisionTS, one per history for VisionTS++.
    expected = [1, 2] if version == "++" else [2, 4]
    assert sorted(len(call) for call in solver.model.calls) == expected


def test_context_is_cut_to_whole_periods(make_solver):
    solver = make_solver("1", seasonality=24, context_length=100)
    solver.forecast_batch([torch.rand(500, 1)], [None], prediction_length=8)
    assert solver.model.configs[-1] == dict(context_len=96, pred_len=8, periodicity=24)
    # A period longer than the context is not drawn.
    solver = make_solver("1", seasonality=1440, context_length=100)
    solver.forecast_batch([torch.rand(500, 1)], [None], prediction_length=8)
    assert solver.model.configs[-1]["periodicity"] == 1
    assert solver.model.configs[-1]["context_len"] == 100


def test_channels_are_independent_for_visionts(make_solver):
    solver = make_solver("1")
    solver.batch_size = 4
    solver.forecast_batch([torch.rand(10, 3)] * 3, [None] * 3, prediction_length=2)
    # One image per channel, 4 images per forward pass.
    shapes = [tuple(c.shape) for c in solver.model.calls]
    assert shapes == [(4, 10, 1), (4, 10, 1), (1, 10, 1)]


def test_visiontspp_chunks_wide_series(make_solver):
    solver = make_solver("++", multivariate=True)
    x = torch.arange(20 * 30, dtype=torch.float32).reshape(20, 30)
    (out,) = solver.forecast_batch([x], [None], prediction_length=3)
    # Two chunks of 14 channels in one pass, then the 2 channels left.
    shapes = sorted(tuple(c.shape) for c in solver.model.calls)
    assert shapes == [(1, 20, 2), (2, 20, 14)]
    torch.testing.assert_close(out[0, :, 4], x[-1])
    assert solver.model.configs[-1]["num_patch_input"] == 7

    solver = make_solver("++")  # channel-independent by default
    solver.forecast_batch([x], [None], prediction_length=3)
    assert {c.shape[2] for c in solver.model.calls} == {1}


def test_gaps_are_filled_and_empty_history_is_rejected(make_solver):
    solver = make_solver("1")
    x = torch.tensor([[1.0], [float("nan")], [3.0], [float("nan")]])
    (out,) = solver.forecast_batch([x], [None], prediction_length=2)
    np.testing.assert_array_equal(solver.model.calls[0][0, :, 0], [1, 1, 3, 3])
    assert out[0, 0, 0] == 3
    with pytest.raises(ValueError, match="empty"):
        solver.forecast_batch([torch.empty(0, 1)], [None], prediction_length=2)
