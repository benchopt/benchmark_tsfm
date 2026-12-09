"""Time-MMD parsing and the dating of its texts, on small in-memory tables.

No download is required.
"""

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("benchopt")
pytest.importorskip("pooch")

from benchmark_utils.covariates import Covariates, TextContext  # noqa: E402


@pytest.fixture(scope="module")
def timemmd():
    path = Path(__file__).resolve().parents[2] / "datasets" / "timemmd.py"
    spec = importlib.util.spec_from_file_location("_timemmd_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weekly(n):
    start = pd.date_range("2024-01-01", periods=n, freq="7D")
    return start, start + pd.Timedelta(days=6)


def test_load_target_sorts_and_trims(timemmd):
    start, end = weekly(6)
    df = pd.DataFrame(
        {
            "start_date": start.astype(str)[::-1],
            "end_date": end.astype(str)[::-1],
            # Newest first: unobserved at both ends, "X" and inf are missing.
            "OT": ["", "5.0", "inf", "X", "2.0", ""],
        }
    )
    values, step_start, step_end = timemmd.load_target(df)
    np.testing.assert_array_equal(values, [2.0, np.nan, np.nan, 5.0])
    assert list(step_start) == list(start[1:5].to_numpy())
    assert list(step_end) == list(end[1:5].to_numpy())
    # Health_AFR has a ``date`` column in place of ``start_date``.
    values, _, _ = timemmd.load_target(df.rename(columns={"start_date": "date"}))
    assert len(values) == 4


def test_text_context_dates_and_drops_empty_facts(timemmd):
    _, end = weekly(4)  # steps end on Jan 7, 14, 21, 28
    texts = pd.DataFrame(
        {
            "end_date": ["2024-01-20", "2024-01-07", "2024-01-08", "2024-01-05", "x"],
            "fact": ["late", "on the day", "next week", "NA (nothing)", None],
        }
    )
    texts.loc[4, "end_date"] = "2024-01-02"
    context = timemmd.text_context(texts, end.to_numpy())
    # In time order; a period ending within step i is known from cutoff i + 1.
    assert context.texts == ["on the day", "next week", "late"]
    np.testing.assert_array_equal(context.available_from, [1, 2, 3])
    lagged = timemmd.text_context(texts, end.to_numpy(), lag=1)
    np.testing.assert_array_equal(lagged.available_from, [2, 3, 4])
    assert lagged.timestamps is None
    dated = timemmd.text_context(texts, end.to_numpy(), timestamps=end.to_numpy())
    assert dated.until(2).timestamps is dated.timestamps


def test_text_follows_the_cutoff():
    context = TextContext(np.array([1, 2, 2, 5]), ["a", "b", "c", "d"])
    assert context.until(0).texts == []
    assert context.until(2).texts == ["a", "b", "c"]
    assert len(context.until(9)) == 4
    with pytest.raises(ValueError, match="sorted"):
        TextContext(np.array([2, 1]), ["a", "b"])

    other = TextContext(np.array([0]), ["z"])
    covariates = Covariates(text=[context, other])
    assert len(covariates) == 2
    assert covariates.select([1]).text == [other]
    window = covariates.slice(0, cutoff=2, horizon=3)
    assert window.text[0].texts == ["a", "b", "c"]
    assert window.hist_covars is None
    with pytest.raises(ValueError, match="same length"):
        Covariates(hist_covars=[np.zeros((3, 1))], text=[context, other])
