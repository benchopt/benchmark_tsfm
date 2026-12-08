"""Wrapper contracts using a deterministic replacement for the Chronicle model.

No model weights, network access or GPU are required. These tests cover the
patching and masking of the inputs, the rolling forecast, batching and the
embedding layout; they do not assess the pretrained model's accuracy.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("einops")
pytest.importorskip("safetensors")
Benchmark = pytest.importorskip("benchopt.benchmark").Benchmark

BENCHMARK_DIR = Path(__file__).parents[2]
(Solver,) = Benchmark(BENCHMARK_DIR).check_solver_patterns(
    ["chronicle"], class_only=True
)
P, D = 32, 6


class FakeModel(torch.nn.Module):
    """Next patch = last valid value + quantile index; hidden = patch means."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.final_norm = torch.nn.Identity()
        self.config = SimpleNamespace(patch_len=P)
        self.bos = 7
        self.calls = []

    def forward(self, idx, ts_patches, ts_mask_in):
        assert (idx == self.bos).all() and idx.shape == (len(ts_patches), 1)
        assert ts_patches.shape == ts_mask_in.shape and ts_patches.shape[2] == P
        self.calls.append((ts_patches.clone(), ts_mask_in.clone()))
        b, n, _ = ts_patches.shape
        mean = (ts_patches * ts_mask_in).sum(-1) / ts_mask_in.sum(-1).clamp(min=1)
        hidden = torch.cat([torch.zeros(b, 1), mean], 1)[..., None].expand(-1, -1, D)
        self.final_norm(hidden)
        last = ts_patches[:, -1, -1]
        quantiles = last[:, None, None, None] + torch.arange(21.0).expand(b, n, P, 21)
        return None, quantiles


@pytest.fixture
def solver():
    solver = Solver.get_instance(stage=1)
    solver.model = FakeModel()
    return solver


def test_model_id_and_levels(solver):
    assert solver.model_id == "InertialAI/Chronicle-stage-1"
    assert Solver.get_instance(stage=2).model_id.endswith("stage-2")
    assert solver.supported_tasks == {"forecasting", "classification"}
    levels = solver.quantile_levels
    assert len(levels) == 21 and levels[0] == 0.05 and levels[10] == 0.5
    assert levels[-1] == 0.95


def test_forecast_shapes_padding_and_rolling(solver):
    x = torch.arange(80.0).reshape(40, 2)  # 40 steps: one padded patch + one
    y = torch.arange(100.0, 164.0).reshape(64, 1)
    out_x, out_y = solver.forecast_batch([x, y], [None] * 2, prediction_length=40)
    assert out_x.shape == (40, 2, 21) and out_y.shape == (40, 1, 21)
    # First patch: last value + quantile index.
    torch.testing.assert_close(out_x[0, :, 0], x[-1])
    torch.testing.assert_close(out_y[:32, 0, 10], torch.full((32,), 163.0 + 10))
    # Second patch continues from the median of the first.
    torch.testing.assert_close(out_y[32:, 0, 10], torch.full((8,), 163.0 + 20))
    # The three channels have two patches each: one batch, two rolling steps.
    assert [tuple(v.shape) for v, _ in solver.model.calls] == [(3, 2, P), (3, 3, P)]
    values, mask = solver.model.calls[0]
    # The 24 steps of left padding of the 40-step channels are masked zeros.
    assert mask[0, 0, :24].sum() == 0 and mask[0, 0, 24:].all() and mask[2].all()
    assert (values[0, 0, :24] == 0).all()


def test_missing_values_are_masked(solver):
    x = torch.arange(32.0)[:, None].clone()
    x[5] = float("nan")
    solver.forecast_batch([x], [None], prediction_length=4)
    values, mask = solver.model.calls[0]
    assert mask[0, 0, 5] == 0 and values[0, 0, 5] == 0 and mask.sum() == 31
    with pytest.raises(ValueError, match="without any value"):
        solver.forecast_batch([torch.full((8, 1), float("nan"))], [None], 4)
    with pytest.raises(ValueError, match="empty"):
        solver.forecast_batch([torch.empty(0, 1)], [None], 4)


def test_context_is_cut(solver):
    solver.context_length = 64
    solver.forecast_batch([torch.rand(500, 1)], [None], prediction_length=70)
    assert [v.shape[1] for v, _ in solver.model.calls] == [2, 2, 2]


def test_time_embed_layout(solver):
    x = torch.stack([torch.full((64,), 1.0), torch.full((64,), 5.0)], dim=1)
    (emb,) = solver.time_embed_batch([x])
    assert emb.shape == (2, 2 * D)  # two patches, two channels of width D
    torch.testing.assert_close(emb[0], torch.tensor([1.0] * D + [5.0] * D))
