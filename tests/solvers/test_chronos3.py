"""Tests for the Chronos3 solver wiring (no model load required)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from benchopt.benchmark import Benchmark

from benchmark_utils.covariates import Covariates, TextContext, labelled_text

BENCHMARK_DIR = Path(__file__).parents[2]

(Solver,) = Benchmark(BENCHMARK_DIR).check_solver_patterns(
    ["chronos3"], class_only=True
)


def test_model_ids_and_tasks():
    assert Solver.get_instance().model_id == "amazon/chronos-3-base"
    assert Solver.get_instance(size="large").model_id == "amazon/chronos-3-large"
    tasks = {"forecasting", "classification", "anomaly_detection"}
    assert Solver.get_instance().supported_tasks == tasks


class FakeTextPipeline:
    """Chronos-3 pipeline: forecasts the number of statements of each item."""

    max_output_patches, model_output_patch_size = 4, 16
    model_context_length = 4096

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
        return pd.DataFrame(rows[::-1])

    def predict_quantiles(self, inputs, prediction_length, **kwargs):
        self.plain.append(len(inputs))
        return [torch.full((1, prediction_length, 9), -1.0) for _ in inputs], None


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
            statement = Statement(sentence=str(text[item_id]), type="waypoint")
            items[item_id] = ItemTranslation(group["timestamp"].iloc[-1], (statement,))
        return ForecastTexts("W-MON", prediction_length, 1, items)


def test_chronos3_translates_dated_free_text():
    solver = Solver.get_instance(translator="anthropic")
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
    calls = solver.model.benchmark_translator.calls
    assert calls == [{"00000000": {"text": "prices rose"}}]
    (frame,) = solver.model.frames
    assert list(frame["timestamp"]) == list(dates[:20])
    # A second pass on the same windows, as the leakage probe does, asks nothing.
    solver.forecast_batch(inputs, covariates, prediction_length=2)
    assert len(solver.model.benchmark_translator.calls) == 1

    # Without a translator, and beyond one pass of 4 patches of 16: no text.
    for kwargs, horizon in ((dict(), 2), (dict(translator="anthropic"), 65)):
        off = Solver.get_instance(**kwargs)
        off.model, off.meta = FakeTextPipeline(), {"freq": "W"}
        off.model.benchmark_translator = FakeTranslator()
        off.model.benchmark_translations = {}
        off.forecast_batch(inputs, covariates, prediction_length=horizon)
        assert off.model.plain == [3] and not off.model.texts
        assert not off.model.benchmark_translator.calls


@pytest.fixture
def translators(monkeypatch):
    """Records the translators that would be made, without their clients."""
    import chronos.chronos3.text as upstream

    import benchmark_utils.chronos3_translator as claude_api

    made = []

    def record(kind):
        def make(model, **kwargs):
            made.append((kind, model, kwargs))
            return FakeTranslator()

        return make

    monkeypatch.setattr(claude_api, "AnthropicTranslator", record("anthropic"))
    monkeypatch.setattr(upstream, "BedrockTranslator", record("aws"))
    monkeypatch.setattr(
        Solver, "load_model", lambda self, device, dtype: FakeTextPipeline()
    )
    return made


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(translator="anthropic"), ("anthropic", "claude-opus-5-5")),
        (dict(translator="aws"), ("aws", "us.anthropic.claude-opus-5-5")),
        (
            dict(translator="anthropic", translator_model="claude-haiku-5-5"),
            ("anthropic", "claude-haiku-5-5"),
        ),
    ],
)
def test_translator_is_loaded_with_the_model(translators, kwargs, expected):
    solver = Solver.get_instance(**kwargs)
    solver.set_objective([np.zeros((8, 1))], None, "forecasting", freq="W")
    ((kind, model, options),) = translators
    assert (kind, model) == expected
    # It translates for this checkpoint: its text version and context.
    assert options == {"text_version": 1, "context_length": 4096}
    assert solver.model.benchmark_translations == {}
    # Another dataset keeps the pipeline, its translator and its translations.
    solver.model.benchmark_translations["key"] = None
    solver.set_objective([np.zeros((8, 1))], None, "forecasting", freq="D")
    assert len(translators) == 1 and "key" in solver.model.benchmark_translations


def test_no_translator_by_default_and_unknown_ones(translators):
    solver = Solver.get_instance()
    solver.set_objective([np.zeros((8, 1))], None, "forecasting", freq="W")
    assert translators == [] and solver.model.benchmark_translator is None
    bad = Solver.get_instance(translator="openai")
    with pytest.raises(ValueError, match="Unknown translator 'openai'"):
        bad.set_objective([np.zeros((8, 1))], None, "forecasting", freq="W")


def test_chronos3_gives_the_fields_of_a_text_to_the_translator():
    solver = Solver.get_instance(translator="anthropic")
    solver.model, solver.meta = FakeTextPipeline(), {"freq": "h"}
    solver.model.benchmark_translator = FakeTranslator()
    solver.model.benchmark_translations = {}
    dates = np.arange("2024-01-01", "2024-01-03", dtype="datetime64[h]")
    history = torch.linspace(1.0, 2.0, 24)[:, None]
    fields = {
        "background": "Load of a city.",
        "scenario": "A heat wave.",
        "constraints": "",
    }

    def window(text):
        return Covariates(text=[TextContext(np.array([24]), [text], dates)])

    covariates = [window(labelled_text(fields)), window("Prices rose.")]
    out = solver.forecast_batch([history, history], covariates, prediction_length=2)
    assert [float(o[0, 0, 0]) for o in out] == [1.0, 1.0]
    # One call per set of field names: upstream wants them equal within a call.
    calls = sorted(solver.model.benchmark_translator.calls, key=str)
    assert calls == [{"00000000": fields}, {"00000001": {"text": "Prices rose."}}]
