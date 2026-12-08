"""GIFT-Eval-CTX instances into the data contract, on a small in-memory table.

No download is required.
"""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
Benchmark = pytest.importorskip("benchopt.benchmark").Benchmark

BENCHMARK_DIR = Path(__file__).parents[2]
(Dataset,) = Benchmark(BENCHMARK_DIR).check_dataset_patterns(
    ["giftevalctx"], class_only=True
)

MACRO = json.dumps(
    {
        "trend": [{"direction": "up", "shape": "linear", "duration": 1.0}],
        "seasonality": None,
        "level_range": [50.0, 150.0],
    }
)
MICRO = json.dumps([{"family": "mean_shift", "start": 1, "end": 2, "intensity": 120.0}])


def instance(dataset, term, item, window, history, future, freq="H"):
    return dict(
        dataset=dataset,
        term=term,
        item_id=item,
        window_id=window,
        history=np.array(history, dtype=float),
        future=np.array(future, dtype=float),
        n_history=len(history),
        n_horizon=len(future),
        frequency=freq,
        macro=MACRO,
        micro=MICRO,
    )


@pytest.fixture
def table(monkeypatch):
    rows = [
        instance("a/H", "short", "item_1", 0, [0.0, np.nan, 10.0, 4.0], [5.0, 6.0]),
        instance("a/H", "short", "item_0", 3, [1.0, 2.0, 3.0], [4.0, 5.0]),
        instance("a/H", "long", "item_0", 0, [1.0, 2.0], [3.0, 4.0, 5.0]),
        instance("b/D", "short", "item_0", 0, [1.0, 2.0], [3.0], freq="D"),
    ]
    df = pd.DataFrame(rows)
    module = __import__(Dataset.__module__, fromlist=["load_instances"])
    monkeypatch.setattr(
        module,
        "load_instances",
        lambda columns=None: df if columns is None else df[columns],
    )
    return df


def test_one_series_per_instance(table):
    data = Dataset.get_instance(dataset_name="a/H", term="short").get_data()
    # Sorted by item then window; the other term and dataset are left out.
    assert [len(x) for x in data["X_test"]] == [5, 6]
    assert data["cutoff_indexes"] == [[3], [4]]
    np.testing.assert_array_equal(data["X_train"][0][:, 0], [1, 2, 3])
    np.testing.assert_array_equal(data["y_test"][0], [[[4.0], [5.0]]])
    assert data["prediction_length"] == 2 and data["y_train"] is None
    assert data["freq"] == "H" and data["seasonality"] == 24
    # The missing history value is imputed and reported.
    np.testing.assert_array_equal(data["X_test"][1][:4, 0], [0, 0, 10, 4])
    assert [int(m.sum()) for m in data["nan_mask"]] == [0, 1]


def test_effects_are_a_text_known_at_the_cutoff(table):
    data = Dataset.get_instance(dataset_name="a/H", term="short").get_data()
    context = data["covariates"].text[1]
    assert len(context.until(3)) == 0 and len(context.until(4)) == 1
    (text,) = context.texts
    assert '"micro"' in text and '"mean_shift"' in text
    # level_range in percent of the history range [0, 10], given in raw units.
    assert "raw-value range [5, 15]" in text

    macro = Dataset.get_instance(dataset_name="a/H", term="short", context="macro")
    (text,) = macro.get_data()["covariates"].text[0].texts
    assert '"trend"' in text and '"micro"' not in text

    none = Dataset.get_instance(dataset_name="a/H", term="short", context="none")
    assert none.get_data()["covariates"].text is None


def test_names_and_missing_groups(table):
    assert Dataset.get_all_parameter_values("dataset_name") == ["a/H", "b/D"]
    assert Dataset.get_instance(dataset_name="b/D").get_data()["seasonality"] == 1
    with pytest.raises(ValueError, match="no 'long' instance"):
        Dataset.get_instance(dataset_name="b/D", term="long").get_data()
