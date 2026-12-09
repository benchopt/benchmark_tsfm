"""Tests for the Chronos2 solver wiring (no model load required)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from benchopt.benchmark import Benchmark

from benchmark_utils.covariates import Covariates, TextContext
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS
from benchmark_utils.gift_eval_ctx import effects_text
from benchmark_utils.inputs import ForecastInput

BENCHMARK_DIR = Path(__file__).parents[2]

(Solver,) = Benchmark(BENCHMARK_DIR).check_solver_patterns(
    ["chronos2"], class_only=True
)


def test_model_ids():
    assert Solver.get_instance(version="2").model_id == "amazon/chronos-2"
    assert (
        Solver.get_instance(version="2-small").model_id == "autogluon/chronos-2-small"
    )
    assert Solver.get_instance(version="3-base").model_id == "amazon/chronos-3-base"


def test_quantile_levels():
    assert (
        Solver.get_instance(version="2-small").quantile_levels
        == CANONICAL_QUANTILE_LEVELS
    )


@pytest.mark.parametrize("cross_learning", [False, True])
def test_cross_learning_batches_one_window_per_series(cross_learning):
    solver = Solver.get_instance(version="2-small", cross_learning=cross_learning)
    batches = []

    def forecast_batch(inputs, covariates, prediction_length):
        batches.append([len(inp) for inp in inputs])
        # The forecast echoes the history length, to check the output order.
        return [torch.full((prediction_length, 1, 1), len(inp)) for inp in inputs]

    solver.forecast_batch = forecast_batch
    x = ForecastInput(
        x=[np.zeros((20, 1)), np.zeros((15, 1))],
        cutoff_indexes=[[10, 15], [5, 10]],
    )
    out = solver.forecast(x, prediction_length=2, quantile_levels=(0.5,))
    if cross_learning:
        # Each batch holds the windows at one distance from the series end.
        assert batches == [[15, 10], [10, 5]]
    else:
        assert batches == [[10, 15, 5, 10]]
    assert [q[:, 0, 0, 0].tolist() for q in out.quantiles] == [[10, 15], [5, 10]]


def test_covariates_follow_fev_bench():
    solver = Solver.get_instance(version="2-small")
    calls = []

    class FakePipeline:
        def predict_quantiles(self, inputs, prediction_length, **kwargs):
            calls.append((inputs, kwargs))
            return [torch.zeros(1, prediction_length, 9) for _ in inputs], None

    solver.model = FakePipeline()
    hist = np.arange(10.0)[:, None]
    future = np.stack([np.arange(10.0) + 100, [0, 1] * 5], axis=-1)
    x = ForecastInput(
        x=[np.zeros((10, 1))],
        cutoff_indexes=[[6]],
        covariates=Covariates(
            hist_covars=[hist],
            future_covars=[future],
            future_categorical=np.array([False, True]),
        ),
    )
    out = solver.forecast(x, 2, quantile_levels=CANONICAL_QUANTILE_LEVELS)
    assert out.quantiles[0].shape == (1, 2, 1, 9)
    ((inp,), kwargs) = calls[0]
    assert kwargs["batch_size"] == 100
    # past-only covariates over the history, known ones over history and horizon
    assert inp["past_covariates"]["hist_0"].tolist() == list(range(6))
    assert inp["past_covariates"]["future_0"].tolist() == list(range(100, 106))
    assert inp["future_covariates"]["future_0"].tolist() == [106, 107]
    # categories are passed as strings, which Chronos-2 encodes itself
    assert inp["future_covariates"]["future_1"].tolist() == ["0.0", "1.0"]
    assert "hist_0" not in inp["future_covariates"]


class FakeTextPipeline:
    """Chronos-3 pipeline: forecasts the number of statements of each item."""

    max_output_patches, model_output_patch_size = 4, 16

    def __init__(self):
        self.model = type(
            "Model", (), {"text_config": type("TC", (), {"text_version": 1})}
        )
        self.frames, self.texts, self.plain = [], [], []

    def predict_df(self, df, prediction_length, quantile_levels, text, **kwargs):
        self.frames.append(df)
        self.texts.append(text)
        rows = []
        for item_id, item in df.groupby("item_id"):
            n = len(text.items[item_id].statements) if item_id in text.items else 0
            assert text.items[item_id].cutoff == item["timestamp"].iloc[-1]
            for step in range(prediction_length):
                row = {"item_id": item_id, "timestamp": step}
                rows.append(row | {str(q): n + step / 10 for q in quantile_levels})
        # Not in item order: the solver sorts.
        return __import__("pandas").DataFrame(rows[::-1])

    def predict_quantiles(self, inputs, prediction_length, **kwargs):
        self.plain.append(len(inputs))
        return [torch.full((1, prediction_length, 9), -1.0) for _ in inputs], None


def effects(history, events):
    macro = '{"trend": [], "seasonality": null, "level_range": [10, 150]}'
    text = effects_text(macro, __import__("json").dumps(events), history)
    return Covariates(text=[TextContext(np.array([len(history)]), [text])])


def test_chronos3_reads_the_structured_effects():
    solver = Solver.get_instance(version="3-base")
    solver.model, solver.meta = FakeTextPipeline(), {"freq": "H"}
    history = np.concatenate([np.linspace(0.0, 100.0, 99), [50.0]]).astype(np.float32)
    shift = dict(family="mean_shift", subtype=None, direction="up", start=1, end=2)
    inputs = [torch.from_numpy(history[:, None])] * 4
    covariates = [
        effects(history, [shift | {"intensity": 120.0}]),
        Covariates(),  # no text
        effects(history, []),
        Covariates(text=[TextContext(np.array([100]), ["Prices rose."])]),
    ]
    out = solver.forecast_batch(inputs, covariates, prediction_length=3)
    # Floor, ceiling and the shift; floor and ceiling; the rest without text.
    assert [o.shape for o in out] == [(3, 1, 9)] * 4
    assert [float(o[0, 0, 0]) for o in out] == [3.0, -1.0, 2.0, -1.0]
    np.testing.assert_allclose(out[0][:, 0, 4], [3.0, 3.1, 3.2])
    assert solver.model.plain == [2]
    (texts,) = solver.model.texts
    assert texts.prediction_length == 3 and len(texts.items) == 2
    (shifted,) = [s for s in texts.items["00000000"].statements if s.value_hints]
    assert shifted.type == "level_shift" and shifted.episodes == ((1, 2),)
    assert shifted.value_hints == (120.0,)
    assert len(solver.model.frames[0]) == 200


def test_chronos3_text_falls_back():
    history = np.concatenate([np.linspace(0.0, 100.0, 99), [50.0]]).astype(np.float32)
    inputs, covariates = [torch.from_numpy(history[:, None])], [effects(history, [])]
    for kwargs, horizon in (
        (dict(version="3-base", use_text=False), 3),
        (dict(version="2"), 3),
        (dict(version="3-base"), 65),  # beyond one pass of 4 patches of 16
    ):
        solver = Solver.get_instance(**kwargs)
        solver.model, solver.meta = FakeTextPipeline(), {"freq": "H"}
        solver.forecast_batch(inputs, covariates, prediction_length=horizon)
        assert solver.model.plain == [1] and not solver.model.texts


class FakeTranslator:
    """Gives every item one statement, as a ``Translator`` would."""

    text_version = 1

    def __init__(self):
        self.calls = []

    def translate_df(self, df, text, prediction_length):
        from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

        self.calls.append(dict(text))
        items = {}
        for item_id, group in df.groupby("item_id"):
            statement = Statement(sentence=text[item_id], type="waypoint")
            items[item_id] = ItemTranslation(group["timestamp"].iloc[-1], (statement,))
        return ForecastTexts("W-MON", prediction_length, 1, items)


def test_chronos3_translates_dated_free_text():
    solver = Solver.get_instance(version="3-base", translator="anthropic")
    solver.model, solver.meta = FakeTextPipeline(), {"freq": "W"}
    solver.model.benchmark_translator = FakeTranslator()
    solver.model.benchmark_translations = {}
    dates = np.arange("2024-01-01", "2024-12-01", 7, dtype="datetime64[D]")
    history = np.linspace(1.0, 2.0, 20, dtype=np.float32)
    dated = TextContext(np.array([5, 9]), ["old news", "prices rose"], dates)
    undated = TextContext(np.array([5]), ["prices rose"])
    inputs = [torch.from_numpy(history[:, None])] * 3
    covariates = [Covariates(text=[c]) for c in (dated, undated, dated.until(3))]
    out = solver.forecast_batch(inputs, covariates, prediction_length=2)
    # The dated window reads its latest text; a text without dates, and a
    # window with no text known yet, are forecast without.
    assert [float(o[0, 0, 0]) for o in out] == [1.0, -1.0, -1.0]
    assert solver.model.benchmark_translator.calls == [{"00000000": "prices rose"}]
    (frame,) = solver.model.frames
    assert list(frame["timestamp"]) == list(dates[:20])
    # A second pass on the same windows, as the leakage probe does, asks nothing.
    solver.forecast_batch(inputs, covariates, prediction_length=2)
    assert len(solver.model.benchmark_translator.calls) == 1

    off = Solver.get_instance(version="3-base")
    off.model, off.meta = FakeTextPipeline(), {"freq": "W"}
    off.forecast_batch(inputs, covariates, prediction_length=2)
    assert off.model.plain == [3] and not off.model.texts
