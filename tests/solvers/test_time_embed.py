"""time_embed contract of every solver with a time_embed_batch, on its test model."""

from pathlib import Path

import numpy as np
import pytest

from benchopt.benchmark import Benchmark

BENCHMARK = Benchmark(Path(__file__).parents[2])
SOLVER_FILES = sorted(
    p
    for p in (BENCHMARK.benchmark_dir / "solvers").glob("*.py")
    if "def time_embed_batch" in p.read_text()
)
LENGTHS = [150, 37, 1030, 513]  # not multiples of any patch length, nor sorted


@pytest.fixture(scope="module", params=SOLVER_FILES, ids=lambda p: p.stem)
def solver(request):
    (Solver,) = [
        S
        for S in BENCHMARK.get_solvers()
        if Path(getattr(S, "_module_filename", "")) == request.param
    ]
    if not Solver.is_installed():
        pytest.skip(f"{Solver.name} is not installed")
    solver = Solver.get_instance(**getattr(Solver, "test_config", {}))
    rng = np.random.default_rng(0)
    X = [rng.standard_normal((64, 2)).astype(np.float32) for _ in range(4)]
    solver.set_objective(X, np.arange(4) % 2, "classification", n_classes=2)
    return solver


def _series(length, seed):
    t = np.arange(length)
    rng = np.random.default_rng(seed)
    return np.stack([np.sin(t / 7 + seed), rng.standard_normal(length)], axis=1).astype(
        np.float32
    )


def test_time_embed_contract(solver):
    series = [_series(n, i) for i, n in enumerate(LENGTHS)]
    embs = solver.time_embed(series)
    assert len(embs) == len(series)
    assert {e.ndim for e in embs} == {2}
    assert len({e.shape[1] for e in embs}) == 1
    assert all(np.isfinite(e).all() for e in embs)
    # longer series get at least as many positions
    order = np.argsort(LENGTHS)
    assert np.all(np.diff([len(embs[i]) for i in order]) >= 0)

    # a series embeds the same alone and amid other lengths
    for i, x in enumerate(series):
        alone = solver.time_embed([x])[0]
        np.testing.assert_allclose(embs[i], alone, rtol=1e-3, atol=1e-3)
