"""Tests for the GIFT-Eval / gluonts forecasting metric semantics."""

import numpy as np
import pytest

from benchmark_utils.metrics import (
    ALL_METRICS,
    _seasonal_naive_scales_per_window,
    mae,
    mase,
    smape,
    windows_valid_mask,
)
from benchmark_utils.outputs import ForecastOutput
from benchmark_utils.windowing import window_contexts, window_row_index


def _point_forecast(point):
    """ForecastOutput with a degenerate fan around ``point`` (M, H, C)."""
    point = np.asarray(point, dtype=np.float64)
    quantiles = point[..., None] * np.ones((1,))
    return ForecastOutput(quantiles=[quantiles], quantile_levels=[0.5])


# Two series, two channels each. A cutoff c means the context is
# series[:c]: the point at index c is the first forecast target.
_SERIES_LIST = [
    np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]]),
    np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 1.0], [6.0, 3.0], [8.0, 1.0]]),
]
_CUTOFFS = [[4], [4]]


def test_scales_per_window_gluonts_semantics():
    # s0 diffs (s=2): |3-1|=2, |4-2|=2 -> 2.0; ch1: 20.0
    # s1 diffs (s=2): ch0: 4.0; ch1: 1,3,1,3 alternates at lag 2 -> 0.0,
    # and a zero scale is *undefined* (dropped), hence NaN
    scales = _seasonal_naive_scales_per_window(_SERIES_LIST, _CUTOFFS, 2)
    np.testing.assert_allclose(scales, [[2.0, 20.0], [4.0, np.nan]])


def test_scales_per_window_constant_context_is_nan():
    series_list = [np.full((5, 1), 3.0)]
    scales = _seasonal_naive_scales_per_window(series_list, [[4]], 2)
    assert np.isnan(scales).all()


def test_scales_per_window_short_context_falls_back_to_season_1():
    series_list = [np.array([[1.0], [4.0]])]
    scales = _seasonal_naive_scales_per_window(series_list, [[2]], 12)
    np.testing.assert_allclose(scales, [[3.0]])


def test_scales_per_window_nan_mask_excludes_imputed_diffs():
    series_list = [np.array([[1.0], [np.nan], [3.0], [5.0]])]
    nan_masks = [np.array([[False], [True], [False], [False]])]
    # the NaN at position 1 kills the diff |3-1|: only |5-3| remains
    scales = _seasonal_naive_scales_per_window(
        series_list, [[4]], 1, nan_masks=nan_masks
    )
    np.testing.assert_allclose(scales, [[2.0]])


def test_mase_per_window_matches_gluonts_aggregation():
    # scales: s0 = (2, 20); s1 = (4, NaN) -> s1 ch1 points dropped
    y_true = np.array([[[6.0, 60.0], [7.0, 70.0]], [[10.0, 1.0], [12.0, 3.0]]])
    forecast = _point_forecast(np.zeros_like(y_true))
    value = mase(
        y_true,
        forecast,
        series_list=_SERIES_LIST,
        cutoff_indexes=_CUTOFFS,
        seasonality=2,
    )
    expected = np.mean([6.0 / 2, 7.0 / 2, 60.0 / 20, 70.0 / 20, 10.0 / 4, 12.0 / 4])
    assert value == pytest.approx(expected)


def test_mase_legacy_fallback_without_histories():
    y_true = np.array([[[3.0], [5.0]]])
    forecast = _point_forecast(np.zeros_like(y_true))
    y_train = np.array([[1.0], [2.0]])
    # legacy scale: mean |diff season 1| of y_train = 1 -> (3 + 5) / 2
    assert mase(y_true, forecast, y_train=y_train, seasonality=1) == 4.0


def test_mase_drops_undefined_scale_points():
    # s1 has a constant context: its scale is undefined, only the s0
    # points are scored
    series_list = [
        np.array([[1.0], [2.0], [3.0], [4.0]]),
        np.array([[1.0], [1.0], [1.0], [1.0]]),
    ]
    cutoffs = [[4], [4]]
    y_true = np.array([[[2.0]], [[5.0]]])
    forecast = _point_forecast(np.zeros_like(y_true))
    value = mase(
        y_true, forecast, series_list=series_list, cutoff_indexes=cutoffs, seasonality=1
    )
    # s0 scale = 1 (mean |diff|), s1 scale undefined -> dropped
    assert value == pytest.approx(2.0)


def test_windows_valid_mask():
    nan_masks = [np.array([[0, 0], [0, 0], [0, 0], [1, 0], [0, 1]], dtype=bool)]
    cutoffs = [[3, 4]]
    # H=1: window 0 covers index 3, window 1 covers 4, channel by channel
    mask = windows_valid_mask(nan_masks, cutoffs, (2, 1, 2))
    np.testing.assert_array_equal(mask, [[[False, True]], [[True, False]]])


def test_mae_valid_mask():
    y_true = np.array([[[1.0], [2.0]]])
    forecast = _point_forecast(np.zeros_like(y_true))
    valid = np.array([[[True], [False]]])
    assert mae(y_true, forecast, valid_mask=valid) == pytest.approx(1.0)


def test_smape_gluonts_formula_drops_zero_zero():
    y_true = np.array([[[0.0], [2.0]]])
    forecast = _point_forecast(np.zeros_like(y_true))
    # 0/0 is undefined and dropped; the remaining point is 2*2/2 = 2
    assert smape(y_true, forecast) == pytest.approx(2.0)


def test_smape_valid_mask():
    y_true = np.array([[[0.0], [2.0]]])
    forecast = _point_forecast(np.zeros_like(y_true))
    valid = np.array([[[True], [False]]])
    # both points are 0/0 or masked: undefined -> NaN
    assert np.isnan(smape(y_true, forecast, valid_mask=valid))


def _fev(name, y_true, forecast, seasonality, series_list, cutoffs, nan_masks=None):
    """``fev_<name>`` called with the keywords the objective passes."""
    valid_mask = None
    if nan_masks is not None:
        valid_mask = windows_valid_mask(nan_masks, cutoffs, y_true.shape)
    return ALL_METRICS[f"fev_{name}"](
        y_true,
        forecast,
        seasonality=seasonality,
        contexts=window_contexts(series_list, cutoffs, nan_masks),
        row_index=window_row_index(cutoffs),
        valid_mask=valid_mask,
    )


def test_fev_metrics_average_per_window_and_channel():
    # Two series ending together, one window each, two channels: the
    # second channel has 10x the error and 10x the scale of the first.
    series_list = [np.array([[0.0, 0.0], [1.0, 10.0], [2.0, 20.0]])] * 2
    cutoffs = [[2], [2]]
    y_true = np.array([[[2.0, 20.0]], [[2.0, 20.0]]])
    forecast = _point_forecast(np.array([[[1.0, 10.0]], [[3.0, 30.0]]]))
    # |err| / scale is 1 everywhere
    assert _fev("mase", y_true, forecast, 1, series_list, cutoffs) == pytest.approx(1.0)
    # per channel 2 * 0.5 * mean|err| / mean|y|: 1 / 2 and 10 / 20
    assert _fev("wql", y_true, forecast, 1, series_list, cutoffs) == pytest.approx(0.5)
    # a point forecast has one level 0.5: QL = |err| and SQL = MASE
    assert _fev("sql", y_true, forecast, 1, series_list, cutoffs) == pytest.approx(1.0)


def test_fev_scaled_metrics_drop_windows_shorter_than_the_season():
    # The first series' context (3 steps) is not longer than the season (3):
    # fev leaves it out, where the pooled MASE falls back to lag 1.
    series_list = [np.arange(5.0)[:, None], np.tile([0.0, 2.0], 4)[:, None]]
    cutoffs = [[3], [6]]
    y_true = np.array([[[3.0], [4.0]], [[0.0], [2.0]]])
    forecast = _point_forecast(y_true + 2.0)
    # second series: scale |x_t - x_{t-3}| = 2, |err| = 2
    assert _fev("mase", y_true, forecast, 3, series_list, cutoffs) == pytest.approx(1.0)
    assert _fev("sql", y_true, forecast, 3, series_list, cutoffs) == pytest.approx(1.0)


def test_fev_wql_floors_the_scale_at_one():
    series_list = [np.zeros((3, 1))]
    y_true = np.zeros((1, 1, 1))
    forecast = _point_forecast(np.full((1, 1, 1), 0.5))
    assert _fev("wql", y_true, forecast, 1, series_list, [[2]]) == pytest.approx(0.5)


def test_fev_metrics_skip_imputed_targets_and_history():
    # The series had a NaN at index 1 (history) and 4 (target), imputed
    # to 0: the fev metrics score as if they were still missing.
    series_list = [np.array([[1.0], [0.0], [3.0], [5.0], [0.0], [9.0]])]
    nan_masks = [np.array([[False], [True], [False], [False], [True], [False]])]
    cutoffs = [[4]]
    y_true = series_list[0][4:][None]  # (1, 2, 1): imputed 0, then 9
    forecast = _point_forecast(np.full_like(y_true, 7.0))
    # scale: only |5 - 3| = 2 survives; target: only |9 - 7| = 2
    for name in ("mase", "sql"):
        value = _fev(name, y_true, forecast, 1, series_list, cutoffs, nan_masks)
        assert value == pytest.approx(1.0)
    # 2 * 0.5 * 2 / |9|
    value = _fev("wql", y_true, forecast, 1, series_list, cutoffs, nan_masks)
    assert value == pytest.approx(2.0 / 9.0)


def test_window_row_index_counts_windows_from_the_end():
    # unsorted cutoffs: the latest cutoff is the last window (0)
    np.testing.assert_array_equal(
        window_row_index([[5, 3, 4], [7]]), [[0, 0], [0, 2], [0, 1], [1, 0]]
    )


def test_window_contexts_restore_imputed_nan():
    series_list = [np.array([[1.0], [0.0], [3.0]])]
    nan_masks = [np.array([[False], [True], [False]])]
    (ctx,) = window_contexts(series_list, [[3]], nan_masks)
    np.testing.assert_array_equal(ctx[:, 0], [1.0, np.nan, 3.0])
    assert series_list[0][1, 0] == 0.0  # the series itself is untouched
