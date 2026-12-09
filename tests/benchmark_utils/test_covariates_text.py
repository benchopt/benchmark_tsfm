"""The dated texts of a series on the covariates."""

import numpy as np
import pytest

from benchmark_utils.covariates import Covariates, TextContext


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


def test_timestamps_stay_with_the_texts():
    dates = np.arange("2024-01-01", "2024-01-08", dtype="datetime64[D]")
    context = TextContext(np.array([3]), ["a"], dates)
    assert context.until(2).timestamps is dates
    assert TextContext(np.array([3]), ["a"]).timestamps is None
