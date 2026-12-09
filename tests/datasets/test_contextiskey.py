"""Context is Key instances into the data contract, on a small in-memory table.

No download is required.
"""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
Benchmark = pytest.importorskip("benchopt.benchmark").Benchmark

from benchmark_utils.covariates import labelled_text, text_fields  # noqa: E402

BENCHMARK_DIR = Path(__file__).parents[2]
(Dataset,) = Benchmark(BENCHMARK_DIR).check_dataset_patterns(
    ["contextiskey"], class_only=True
)


def instance(name, seed, n_past, n_future, scenario="", season=24):
    index = pd.date_range("2024-03-01", periods=n_past + n_future, freq="h")
    frame = pd.DataFrame(
        {"other": 0.0, "load": np.arange(n_past + n_future, dtype=float)}, index=index
    )
    return dict(
        name=name,
        seed=seed,
        background="Load of a city.",
        scenario=scenario,
        constraints="",
        seasonal_period=season,
        past_time=frame.iloc[:n_past].to_json(),
        future_time=frame.iloc[n_past:].to_json(),
    )


@pytest.fixture
def table(monkeypatch):
    rows = [
        instance("Heat", 2, 10, 4, scenario="A heat wave from 2024-03-01 11:00."),
        instance("Heat", 1, 8, 4),
        instance("Heat", 3, 9, 6),
        instance("Speed", 1, 5, 3, season=-1),
    ]
    df = pd.DataFrame(rows)
    module = __import__(Dataset.__module__, fromlist=["load_instances"])
    monkeypatch.setattr(
        module,
        "load_instances",
        lambda split="test", columns=None: df if columns is None else df[columns],
    )
    return df


def test_one_series_per_instance(table):
    data = Dataset.get_instance(task_name="Heat").get_data()
    # By seed, the instances of the most frequent horizon; the target is the
    # last column of the stored frames.
    assert data["prediction_length"] == 4 and data["task"] == "forecasting"
    assert [len(x) for x in data["X_test"]] == [12, 14]
    assert data["cutoff_indexes"] == [[8], [10]]
    np.testing.assert_array_equal(data["X_train"][0][:, 0], np.arange(8))
    np.testing.assert_array_equal(data["y_test"][1], [[[10.0], [11.0], [12.0], [13.0]]])
    assert data["freq"] == "h" and data["seasonality"] == 24 and data["y_train"] is None


def test_text_fields_and_timestamps(table):
    data = Dataset.get_instance(task_name="Heat").get_data()
    context = data["covariates"].text[1]
    assert len(context.until(9)) == 0 and len(context.until(10)) == 1
    assert text_fields(context.texts[0]) == {
        "background": "Load of a city.",
        "scenario": "A heat wave from 2024-03-01 11:00.",
        "constraints": "",
    }
    # The dates of the history and of the horizon.
    assert len(context.timestamps) == 14
    assert context.timestamps[10] == np.datetime64("2024-03-01T10:00")


def test_other_horizons_and_unknown_tasks(table):
    long = Dataset.get_instance(task_name="Heat", prediction_length=6).get_data()
    assert [len(x) for x in long["X_test"]] == [15]
    assert Dataset.get_instance(task_name="Speed").get_data()["seasonality"] == 1
    assert Dataset.get_all_parameter_values("task_name") == ["Heat", "Speed"]
    with pytest.raises(ValueError, match="horizons are"):
        Dataset.get_instance(task_name="Heat", prediction_length=5).get_data()
    with pytest.raises(ValueError, match="no task"):
        Dataset.get_instance(task_name="Rain").get_data()


def test_labelled_text_round_trip():
    fields = {"background": "A\nB", "scenario": "", "constraints": "x <= 3 [units]"}
    assert text_fields(labelled_text(fields)) == fields
    assert text_fields("Prices rose.") == {"text": "Prices rose."}
    assert text_fields("Note:\n[not a field]\nmore") == {
        "text": "Note:\n[not a field]\nmore"
    }
