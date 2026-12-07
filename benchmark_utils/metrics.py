"""
Metric wrappers for all four tasks.

Relies on sklearn (classification + AD) and numpy for forecasting and
event detection. Forecasting metrics consume a :class:`ForecastOutput`
so probabilistic metrics (CRPS, WQL, MCIS, Pinball) see the full
quantile fan; point metrics extract the median internally.

Signatures
----------
forecasting        : metric(y_true, forecast: ForecastOutput, **kw) -> float
classification     : metric(y_true, y_pred) -> float
anomaly_detection  : metric(y_true, y_score) -> float
event_detection    : metric(y_true, y_pred, **kw) -> float
"""

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from benchmark_utils.outputs import ForecastOutput
from benchmark_utils.eval_protocols import PROTOCOLS, QUANTILE_LEVELS, Protocol
from benchmark_utils.windowing import windows_by_distance_to_end

# sklearn accepts int (0/1) for zero_division at runtime, but its stub only
# types the str sentinel "warn"; typing the value as Any keeps pyright happy.
_ZERO_DIV: Any = 0

# ---------------------------------------------------------------------------
# Forecasting — internal helpers
# ---------------------------------------------------------------------------


def _abs_error(y_true, y_pred):
    return np.abs(y_true - y_pred)


def _squared_error(y_true, y_pred):
    return (y_true - y_pred) ** 2


def _sape(y_true, y_pred):
    """Symmetric absolute percentage error, gluonts formula."""
    return 2 * _abs_error(y_true, y_pred) / (np.abs(y_true) + np.abs(y_pred))


def _pinball_loss(y_true, q_pred, q):
    """Pinball loss of the level-``q`` forecast ``q_pred``."""
    diff = y_true - q_pred
    return np.maximum(q * diff, (q - 1.0) * diff)


def _stacked(forecast: ForecastOutput):
    """Return (quantiles (M,H,C,Q), levels (Q,)) — flattening if needed."""
    if len(forecast.quantiles) != 1:
        forecast = forecast.flatten()
    if not forecast.quantiles:
        raise ValueError("ForecastOutput is empty — no predictions to score")
    return forecast.quantiles[0], np.asarray(forecast.quantile_levels, dtype=np.float64)


def _point_from_forecast(forecast: ForecastOutput) -> np.ndarray:
    """Extract (M, H, C) point forecast — median when available, else mean."""
    quants, levels = _stacked(forecast)
    if 0.5 in levels:
        return quants[..., np.where(levels == 0.5)[0].item()]
    return quants.mean(axis=-1)


def _seasonal_naive_scale(y_train: Iterable[np.ndarray], seasonality: int) -> float:
    """MAE of the seasonal-naive forecast on training series. Used by MASE."""
    scales = []
    for ts in y_train:
        ts = np.asarray(ts)
        if ts.shape[0] > seasonality:
            scales.append(float(np.mean(np.abs(ts[seasonality:] - ts[:-seasonality]))))
    scale = float(np.mean(scales)) if scales else 1.0
    return scale if scale != 0 else 1.0


def _seasonal_naive_scales_per_window(
    series_list: Iterable[np.ndarray],
    cutoff_indexes: Iterable[Sequence[int]],
    seasonality: int,
    nan_masks: Sequence[np.ndarray | None] | None = None,
    lag1_fallback: bool = True,
) -> np.ndarray:
    """Seasonal-naive scale per window and channel, following
    ``gluonts.ev.ts_stats.seasonal_error`` on the context available at
    each cutoff. Diffs touching an imputed point are excluded.

    Parameters
    ----------
    series_list : list of np.ndarray (T_i, C)
        The full series, time first.
    cutoff_indexes : list of list of int
        For each series, the timesteps at which a window starts.
    seasonality : int
    nan_masks : list of np.ndarray (T_i, C) of bool, or None
        NaN locations of the targets before imputation.
    lag1_fallback : bool
        With a context not longer than the season, fall back to
        seasonality 1 as gluonts. Otherwise the scale is NaN, as fev.

    Returns
    -------
    np.ndarray (M, C)
        One scale per window, flattened series-major then cutoff-minor.
    """
    scales = []
    if nan_masks is None:
        nan_masks = [None] * len(series_list)
    for series, cutoffs, nan_mask in zip(series_list, cutoff_indexes, nan_masks):
        series = np.asarray(series)
        for cutoff in cutoffs:
            ctx = series[:cutoff]
            s = seasonality
            if seasonality >= ctx.shape[0]:
                if not lag1_fallback:
                    scales.append(np.full(series.shape[1], np.nan))
                    continue
                s = 1
            diff = np.abs(ctx[s:] - ctx[:-s])
            if nan_mask is not None:
                nm = nan_mask[:cutoff]
                diff = np.where(nm[s:] | nm[:-s], np.nan, diff)
                # a channel with no valid diff gets a NaN scale, which
                # drops its scaled errors downstream
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    scale = np.nanmean(diff, axis=0)
            else:
                scale = diff.mean(axis=0)
            # a constant context has a zero scale: the scaled errors are
            # undefined, drop them as well
            scale = np.where(scale == 0.0, np.nan, scale)
            scales.append(scale)
    return np.stack(scales, axis=0)


def _pinball_per_level(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pinball loss array of shape (Q,): mean over (M, H, C) for each level."""
    quants, levels = _stacked(forecast)  # (M,H,C,Q), (Q,)
    loss = _pinball_loss(y_true[..., None], quants, levels.reshape(1, 1, 1, -1))
    if valid_mask is not None:
        return loss[valid_mask].mean(axis=0)  # (Q,)
    return loss.mean(axis=(0, 1, 2))  # (Q,)


# ---------------------------------------------------------------------------
# Forecasting — point metrics
# ---------------------------------------------------------------------------


def mae(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """Mean Absolute Error, averaged over all windows, horizons, channels."""
    err = _abs_error(y_true, _point_from_forecast(forecast))
    return _masked_mean(err, valid_mask)


def mse(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """Mean Squared Error, averaged over all windows, horizons, channels."""
    err = _squared_error(y_true, _point_from_forecast(forecast))
    return _masked_mean(err, valid_mask)


def rmse(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    return float(np.sqrt(mse(y_true, forecast, valid_mask)))


def mase(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    y_train: Iterable[np.ndarray] | None = None,
    seasonality: int = 1,
    series_list: Iterable[np.ndarray] | None = None,
    cutoff_indexes: Iterable[Sequence[int]] | None = None,
    nan_masks: Sequence[np.ndarray | None] | None = None,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """Mean Absolute Scaled Error, aggregated like
    ``gluonts.evaluate_forecasts(..., axis=None)``.

    The scale of each window is the seasonal-naive MAE of the context
    seen at its cutoff, and the score is the mean of the per-point
    scaled errors (not the ratio of two aggregated means). Requires
    ``series_list`` and ``cutoff_indexes``; without them, falls back to a
    single scale computed on ``y_train``.

    ``nan_masks`` holds the NaN locations of the original
    (pre-imputation) targets: diffs touching an imputed point are
    excluded from the scale, and ``valid_mask`` (M, H, C) excludes the
    imputed targets themselves.
    """
    err = _abs_error(y_true, _point_from_forecast(forecast))
    if series_list is not None and cutoff_indexes is not None:
        scales = _seasonal_naive_scales_per_window(
            series_list, cutoff_indexes, seasonality, nan_masks
        )
        scaled = err / scales[:, None, :]
        if valid_mask is None:
            valid_mask = np.ones(err.shape, dtype=bool)
        # windows with an undefined scale (NaN) are dropped
        valid_mask = valid_mask & ~np.isnan(scales)[:, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.mean(scaled[valid_mask]))
    scale = _seasonal_naive_scale(y_train, seasonality)
    return float(np.mean(err) / scale)


def _masked_mean(values: np.ndarray, valid_mask: np.ndarray | None) -> float:
    if valid_mask is None:
        return float(np.mean(values))
    return float(np.mean(values[valid_mask]))


def windows_valid_mask(
    nan_masks: Sequence[np.ndarray],
    cutoff_indexes: Sequence[Sequence[int]],
    target_shape: tuple[int, ...],
) -> np.ndarray:
    """Validity mask of the (M, H, C) target array: False on the points
    that were imputed in the original targets. Takes the per-series
    (T, C) NaN masks and the jagged cutoffs, in the flattened
    series-major / cutoff-minor window order."""
    valid = np.ones(target_shape, dtype=bool)
    i = 0
    for nan_mask, cutoffs in zip(nan_masks, cutoff_indexes):
        for cutoff in cutoffs:
            valid[i] = ~nan_mask[cutoff : cutoff + target_shape[1]]
            i += 1
    return valid


def smape(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """Symmetric Mean Absolute Percentage Error, gluonts formula:
    ``2|y - yhat| / (|y| + |yhat|)``. Undefined (0/0) points are
    dropped from the mean."""
    with np.errstate(divide="ignore", invalid="ignore"):
        per_point = _sape(y_true, _point_from_forecast(forecast))
    if valid_mask is not None:
        per_point = per_point[valid_mask]
    valid = per_point[~np.isnan(per_point)]
    if valid.size == 0:
        return float("nan")
    return float(valid.mean())


def skill_score_ratio(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    y_train: Iterable[np.ndarray],
    seasonality: int = 1,
    **_,
) -> float:
    """1 - MAE_model / MAE_naive.

    ``MAE_naive`` is the seasonal-naive MAE on the training series (same
    scale as :func:`mase`), so the score is identical to ``1 - mase``.
    Positive = better than naive; 0 = parity; negative = worse.
    """
    scale = _seasonal_naive_scale(y_train, seasonality)
    model_mae = float(np.mean(_abs_error(y_true, _point_from_forecast(forecast))))
    return float(1.0 - model_mae / scale)


# ---------------------------------------------------------------------------
# Forecasting — probabilistic metrics
# ---------------------------------------------------------------------------


def pinball(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """Mean pinball (quantile) loss, averaged over all quantile levels."""
    return float(_pinball_per_level(y_true, forecast, valid_mask).mean())


def crps(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """CRPS approximated by the quantile-score formula: 2 * mean pinball loss.

    Converges to the true CRPS as the quantile grid becomes dense.
    """
    return 2.0 * pinball(y_true, forecast, valid_mask)


def wql(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """Weighted Quantile Loss (Salinas et al. / Chronos).

    ``WQL = (1/Q) sum_q [ 2 * sum_t pinball_q(y_t) / sum_t |y_t| ]``
    """
    if valid_mask is not None:
        y_valid = y_true[valid_mask]
        denom = float(np.sum(np.abs(y_valid)))
    else:
        y_valid = y_true
        denom = float(np.sum(np.abs(y_true)))
    _, levels = _stacked(forecast)
    if denom == 0:
        return float("nan")
    n_elem = float(y_valid.size)
    # _pinball_per_level returns a mean: multiply by N to get the sum
    per_level = _pinball_per_level(y_true, forecast, valid_mask)
    per_level_sum = per_level * n_elem
    return float(2.0 * per_level_sum.sum() / (len(levels) * denom))


def fev_mase(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    seasonality: int = 1,
    series_list: Sequence[np.ndarray] | None = None,
    cutoff_indexes: Sequence[Sequence[int]] | None = None,
    nan_masks: Sequence[np.ndarray] | None = None,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """MASE aggregated as fev-bench: mean per window and channel, then over
    channels and windows. Contexts not longer than the season are left out.
    """
    scales = _seasonal_naive_scales_per_window(
        series_list, cutoff_indexes, seasonality, nan_masks, lag1_fallback=False
    )
    err = np.abs(y_true - _point_from_forecast(forecast)) / scales[:, None, :]
    if valid_mask is not None:
        err = np.where(valid_mask, err, np.nan)
    # NaN skipped within a window (fev's ``_safemean``), not across channels.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_window = [
            np.mean(np.nanmean(err[w], axis=(0, 1)))
            for w in windows_by_distance_to_end(series_list, cutoff_indexes)
        ]
    return float(np.mean(per_window))


def fev_sql(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    seasonality: int = 1,
    series_list: Sequence[np.ndarray] | None = None,
    cutoff_indexes: Sequence[Sequence[int]] | None = None,
    nan_masks: Sequence[np.ndarray] | None = None,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """Scaled Quantile Loss: quantile loss over the seasonal-naive scale,
    averaged over levels and aggregated as :func:`fev_mase`.

    A median-only forecast scores as its copy on symmetric levels, where
    ``|1{y <= q} - level|`` averages to 0.5.
    """
    scales = _seasonal_naive_scales_per_window(
        series_list, cutoff_indexes, seasonality, nan_masks, lag1_fallback=False
    )
    q, levels = _stacked(forecast)
    y = y_true if valid_mask is None else np.where(valid_mask, y_true, np.nan)
    ql = 2 * np.abs((y[..., None] - q) * ((y[..., None] <= q) - levels))
    sql = ql / scales[:, None, :, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_window = [
            np.mean(np.nanmean(sql[w], axis=(0, 1, 3)))
            for w in windows_by_distance_to_end(series_list, cutoff_indexes)
        ]
    return float(np.mean(per_window))


def fev_wql(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    series_list: Sequence[np.ndarray] | None = None,
    cutoff_indexes: Sequence[Sequence[int]] | None = None,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """WQL aggregated as :func:`fev_mase`, with ``mean|y|`` floored at 1
    (fev-bench's ``epsilon``)."""
    q, levels = _stacked(forecast)
    y = y_true if valid_mask is None else np.where(valid_mask, y_true, np.nan)
    ql = 2 * np.abs((y[..., None] - q) * ((y[..., None] <= q) - levels))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_window = [
            np.mean(
                np.nanmean(ql[w], axis=(0, 1, 3))
                / np.maximum(np.nanmean(np.abs(y[w]), axis=(0, 1)), 1.0)
            )
            for w in windows_by_distance_to_end(series_list, cutoff_indexes)
        ]
    return float(np.mean(per_window))


def mcis(
    y_true: np.ndarray,
    forecast: ForecastOutput,
    alpha: float = 0.05,
    valid_mask: np.ndarray | None = None,
    **_,
) -> float:
    """Mean Coverage Interval Score for a ``(1 - alpha)`` prediction interval.

    ``IS_alpha = (U - L) + (2/alpha)(L - y) 1[y < L] + (2/alpha)(y - U) 1[y > U]``

    The lower / upper bounds are taken from the quantile levels closest to
    ``alpha/2`` and ``1 - alpha/2``. With the standard Chronos quantile
    grid (0.1, …, 0.9), an ``alpha=0.05`` request snaps to the 0.1 / 0.9
    bounds — effectively scoring an 80% PI on its 95% schedule.
    """
    quants, levels = _stacked(forecast)
    li = int(np.argmin(np.abs(levels - alpha / 2.0)))
    ui = int(np.argmin(np.abs(levels - (1.0 - alpha / 2.0))))
    lower = quants[..., li]  # (M, H, C)
    upper = quants[..., ui]
    under = np.maximum(0.0, lower - y_true)
    over = np.maximum(0.0, y_true - upper)
    score = (upper - lower) + (2.0 / alpha) * (under + over)
    return _masked_mean(score, valid_mask)


# ---------------------------------------------------------------------------
# Forecasting — benchmark protocols (upstream-exact)
#
# ``gluonts_*`` (GIFT-Eval / BOOM), ``fev_*`` (fev-bench) and ``time_*``
# (TIME) reproduce each benchmark's own scoring. They differ from the
# generic metrics above (e.g. MASE scaled by each window's own history,
# NaN-aware averaging), hence the prefix. One engine below serves all of
# them; what each benchmark does differently is configured as a
# ``Protocol`` in :mod:`benchmark_utils.eval_protocols`.
# ---------------------------------------------------------------------------

_MEDIAN = QUANTILE_LEVELS.index(0.5)


def _level_columns(forecast: ForecastOutput, label: str):
    """Stacked (M, H, C, Q) quantiles and the column of each level 0.1..0.9.

    Levels are matched with a 1e-6 tolerance, so a superset (Chronos-2)
    works. A median-only point forecast (``quantile_levels=(0.5,)``) maps
    all nine levels to its single column, i.e. it is scored as a
    degenerate distribution (what upstream's savers compute when every
    quantile equals the point forecast). Any other missing level is an
    error: we never interpolate quantiles.
    """
    if len(forecast.quantiles) != 1:
        forecast = forecast.flatten()
    if not forecast.quantiles:
        raise ValueError("ForecastOutput is empty — no predictions to score")
    quants = forecast.quantiles[0]
    levels = np.asarray(forecast.quantile_levels, dtype=np.float64)
    if levels.shape == (1,) and abs(levels[0] - 0.5) <= 1e-6:
        return quants, [0] * len(QUANTILE_LEVELS)
    cols = []
    for q in QUANTILE_LEVELS:
        match = np.flatnonzero(np.abs(levels - q) <= 1e-6)
        if match.size != 1:
            raise ValueError(
                f"{label} metrics need the quantile levels "
                f"{QUANTILE_LEVELS} (or a median-only point forecast); "
                f"level {q} is missing from the forecast's {levels.tolist()}."
            )
        cols.append(int(match[0]))
    return quants, cols


class _Inputs:
    """Truth, forecast and validity, shared by every metric of one call."""

    def __init__(self, protocol: Protocol, y_true, forecast: ForecastOutput):
        quants, cols = _level_columns(forecast, protocol.label)
        self.gt = np.asarray(y_true, dtype=np.float64)  # (M, H, C)
        self.quants, self.cols = quants, cols
        self.median = self.quantile(_MEDIAN)
        if protocol.missing == "nonfinite":
            self.valid = np.isfinite(self.gt)
        else:
            self.valid = ~np.isnan(self.gt)

    def quantile(self, k: int) -> np.ndarray:
        """(M, H, C) float64 forecast of level ``QUANTILE_LEVELS[k]``."""
        return self.quants[..., self.cols[k]].astype(np.float64)

    def forecast_is_finite(self) -> bool:
        return bool(np.isfinite(self.quants[..., sorted(set(self.cols))]).all())


# ---------------------------------------------------------------------------
# Protocol metrics: seasonal-naive scale
# ---------------------------------------------------------------------------


def seasonal_scale(contexts, n_variates: int, seasonality: int, protocol) -> np.ndarray:
    """(M, C) seasonal-naive MAE of each row's history; NaN where undefined.

    ``contexts[m]`` is the ``(cutoff, C)`` history of row ``m``. The
    scale is undefined (NaN) when there is no usable lag pair and when
    it is zero, so the values it would divide drop out.
    """
    if isinstance(protocol, str):
        protocol = PROTOCOLS[protocol]
    m = int(seasonality)
    scale = np.full((len(contexts), n_variates), np.nan)
    for row, ctx in enumerate(contexts):
        ctx = np.asarray(ctx, dtype=np.float64).reshape(len(ctx), -1)
        if protocol.history_nan == "collapse":
            for v in range(n_variates):
                c = ctx[:, v]
                c = c[
                    np.isfinite(c) if protocol.missing == "nonfinite" else ~np.isnan(c)
                ]
                if len(c) > m:
                    s = np.mean(np.abs(c[m:] - c[:-m]))
                    if s > 0:
                        scale[row, v] = s
            continue
        lag = 1 if protocol.short_history == "lag1" and m > len(ctx) else m
        if len(ctx) <= lag:
            continue
        head, tail = ctx[lag:], ctx[:-lag]
        diff = np.abs(head - tail)
        if protocol.missing == "nonfinite":
            keep = np.isfinite(head) & np.isfinite(tail)
        else:
            keep = ~np.isnan(diff)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(keep, diff, 0.0).sum(axis=0) / keep.sum(axis=0)
        scale[row] = np.where(s > 0, s, np.nan)
    return scale


# ---------------------------------------------------------------------------
# Protocol metrics: per-step statistics
# ---------------------------------------------------------------------------


def _ape(inp):
    return _abs_error(inp.gt, inp.median) / np.abs(inp.gt)


def _quantile_losses(inp):
    """One (M, H, C) array of ``QL_q = 2 pinball_q`` per level."""
    return [
        2 * _pinball_loss(inp.gt, inp.quantile(k), q)
        for k, q in enumerate(QUANTILE_LEVELS)
    ]


@dataclass(frozen=True)
class _Metric:
    """``kind="mean"``: mean of ``stat`` (``/ s`` if ``scaled``).
    ``kind="ratio"``: ``stat`` over ``|y|``. ``per_level`` metrics are
    averaged over the nine quantile levels; ``post`` maps each unit's
    value (e.g. sqrt for RMSE)."""

    kind: str
    stat: object
    scaled: bool = False
    per_level: bool = False
    drop_nonfinite: bool = False
    post: object = None


def _point(error):
    """Per-step ``error`` of the median forecast."""
    return lambda inp: error(inp.gt, inp.median)


_METRICS = {
    "mae": _Metric("mean", _point(_abs_error)),
    "mse": _Metric("mean", _point(_squared_error)),
    "rmse": _Metric("mean", _point(_squared_error), post=np.sqrt),
    "mape": _Metric("mean", _ape, drop_nonfinite=True),
    "smape": _Metric("mean", _point(_sape), drop_nonfinite=True),
    "mase": _Metric("mean", _point(_abs_error), scaled=True),
    "nd": _Metric("ratio", _point(_abs_error)),
    "wql": _Metric("ratio", _quantile_losses, per_level=True),
    "sql": _Metric("mean", _quantile_losses, scaled=True, per_level=True),
}


# ---------------------------------------------------------------------------
# Protocol metrics: reduction over units
# ---------------------------------------------------------------------------


class _Units:
    """Per-unit sums, as a (G, C) array: G is 1 (``unit="all"``, pooled
    over variates too), the number of windows (``"window"``) or of rows
    (``"cell"``)."""

    def __init__(self, unit: str, n_rows: int, row_index, name: str):
        self.unit = unit
        if unit != "window":
            return
        if row_index is None:
            raise ValueError(
                f"{name} needs each row's window: the objective passes it as "
                "the ``row_index`` keyword ((series, window from the end) "
                "per row of y_true)."
            )
        row_index = np.asarray(row_index).reshape(-1, 2)
        if len(row_index) != n_rows:
            raise ValueError(
                f"Got a row_index of {len(row_index)} rows for {n_rows} "
                "forecast windows."
            )
        # fev scores windows in time order: farthest from the end first.
        from_end = row_index[:, 1]
        self.windows = [
            np.flatnonzero(from_end == k) for k in np.unique(from_end)[::-1]
        ]

    def sum(self, values, keep):
        """Per-unit sum of ``values`` over the kept entries, and their count."""
        values = np.where(keep, values, 0.0)
        if self.unit == "cell":
            return values.sum(axis=1), keep.sum(axis=1)
        if self.unit == "all":
            return values.sum().reshape(1, 1), keep.sum().reshape(1, 1)
        totals = [values[rows].sum(axis=(0, 1)) for rows in self.windows]
        counts = [keep[rows].sum(axis=(0, 1)) for rows in self.windows]
        return np.stack(totals), np.stack(counts)


def _combine(unit: str, values) -> float:
    """Average (G, C) per-unit values into the task value."""
    if unit == "all":
        return float(values[0, 0])
    if unit == "window":
        # fev: np.mean over target dims per window, then over windows.
        return float(np.mean([float(np.mean(per_dim)) for per_dim in values]))
    if np.isnan(values).all():
        return float("nan")
    return float(np.nanmean(values))


def _unit_values(p, metric, name, inp, contexts, seasonality, row_index):
    """(G, C) value of a core ``metric`` per unit (see :class:`_Units`)."""
    units = _Units(p.unit, inp.gt.shape[0], row_index, name)
    scale = None
    if metric.scaled:
        if contexts is None:
            raise ValueError(
                f"{name} needs the per-window history: the objective passes "
                "it as the ``contexts`` keyword (one array per row of y_true)."
            )
        if len(contexts) != inp.gt.shape[0]:
            raise ValueError(
                f"Got {len(contexts)} contexts for {inp.gt.shape[0]} forecast windows."
            )
        scale = seasonal_scale(contexts, inp.gt.shape[2], seasonality, p)
    # The scale is constant over a cell: there, divide the cell's mean
    # once, as TIME computes ``MAE / s``. Elsewhere, scale each step.
    scale_after = metric.scaled and p.unit == "cell"
    drop = metric.drop_nonfinite or (metric.scaled and p.scaled_nonfinite == "drop")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        stats = metric.stat(inp)
        if metric.kind == "ratio":
            den, n_den = units.sum(np.abs(inp.gt), inp.valid)
        values = []
        for x in stats if metric.per_level else [stats]:
            if metric.scaled and not scale_after:
                x = x / scale[:, None, :]
            keep = inp.valid & np.isfinite(x) if drop else inp.valid
            total, n = units.sum(x, keep)
            if metric.kind == "mean":
                value = total / n
                if scale_after:
                    value = value / scale
            elif p.ratio_eps is not None:
                value = (total / n) / np.maximum(den / n_den, p.ratio_eps)
            elif p.zero_denominator == "nan":
                value = np.where(den > 0, total / den, np.nan)
            else:
                value = total / den
            values.append(value)
        if metric.per_level:
            value = np.stack(values, axis=-1).mean(axis=-1)
        else:
            value = values[0]
        return metric.post(value) if metric.post is not None else value


def protocol_unit_values(
    protocol: str,
    metric: str,
    y_true,
    forecast: ForecastOutput,
    contexts=None,
    seasonality=1,
    row_index=None,
):
    """Per-unit (G, C) values of a core ``metric`` under ``protocol``.

    For ``unit="cell"`` (TIME) these are the per-(row, variate) cells
    upstream stores. The registered metric averages them; the
    invalid-forecast rule is not applied here.
    """
    p = PROTOCOLS[protocol]
    return _unit_values(
        p,
        _METRICS[metric],
        f"{protocol}_{metric}",
        _Inputs(p, y_true, forecast),
        contexts,
        seasonality,
        row_index,
    )


def _make_metric(p: Protocol, exposed: str, core: str):
    name = f"{p.name}_{exposed}"

    def metric(
        y_true,
        forecast: ForecastOutput,
        contexts=None,
        seasonality=1,
        row_index=None,
        **_,
    ):
        inp = _Inputs(p, y_true, forecast)
        if p.invalid_forecast == "nan" and not inp.forecast_is_finite():
            warnings.warn(
                f"{name}: the forecast has NaN or inf values, which {p.label} "
                "rejects; reporting NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            return float("nan")
        values = _unit_values(
            p, _METRICS[core], name, inp, contexts, seasonality, row_index
        )
        return _combine(p.unit, values)

    metric.__name__ = metric.__qualname__ = name
    metric.__doc__ = (
        f"``{core}`` scored as {p.label} does (see benchmark_utils.eval_protocols)."
    )
    return metric


# ``<protocol>_<metric>`` → metric(y_true, forecast, contexts=None,
# seasonality=1, row_index=None, **_), generated from the protocols.
PROTOCOL_METRICS = {
    f"{p.name}_{exposed}": _make_metric(p, exposed, core)
    for p in PROTOCOLS.values()
    for exposed, core in p.metrics
}

# Per-cell values of the cell-unit protocols (TIME), as upstream stores
# them: ``<protocol>_<metric>_cells(y_true, forecast, contexts=None,
# seasonality=1)`` → (rows, variates).
PROTOCOL_CELLS = {
    f"{p.name}_{exposed}_cells": partial(protocol_unit_values, p.name, core)
    for p in PROTOCOLS.values()
    if p.unit == "cell"
    for exposed, core in p.metrics
}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def accuracy(y_true, y_pred):
    return float(accuracy_score(y_true, y_pred))


def balanced_accuracy(y_true, y_pred):
    return float(balanced_accuracy_score(y_true, y_pred))


def f1_weighted(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=_ZERO_DIV))


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------


def auc_roc(y_true, y_score):
    """Area under ROC curve. Expects point-level scores and labels.

    Parameters
    ----------
    y_true  : list of (T_j,) int arrays, concatenated
    y_score : list of (T_j,) float arrays, concatenated
    """
    y_true = np.concatenate([np.asarray(y) for y in y_true])
    y_score = np.concatenate([np.asarray(y) for y in y_score])
    if y_true.sum() == 0:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def auc_pr(y_true, y_score):
    """Area under Precision-Recall curve."""
    y_true = np.concatenate([np.asarray(y) for y in y_true])
    y_score = np.concatenate([np.asarray(y) for y in y_score])
    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def f1_pa(y_true, y_score, threshold=None):
    """F1 with point-adjust (PA): if any point in an anomaly segment is
    detected, the entire segment is counted as detected.

    Parameters
    ----------
    y_true  : list of (T_j,) int arrays
    y_score : list of (T_j,) float arrays
    threshold : float or None
        If None, the threshold is chosen to maximise F1 on the test set
        (oracle threshold — for benchmarking purposes only).
    """
    y_true_cat = np.concatenate([np.asarray(y) for y in y_true])
    y_score_cat = np.concatenate([np.asarray(y) for y in y_score])

    if threshold is None:
        # Oracle: sweep thresholds and pick best F1 after point-adjust
        thresholds = np.percentile(y_score_cat, np.arange(0, 100, 1))
        best_f1 = 0.0
        for thr in thresholds:
            y_pred = (y_score_cat >= thr).astype(int)
            y_pred_pa = _point_adjust(y_true_cat, y_pred)
            f = float(f1_score(y_true_cat, y_pred_pa, zero_division=_ZERO_DIV))
            if f > best_f1:
                best_f1 = f
        return best_f1

    y_pred = (y_score_cat >= threshold).astype(int)
    y_pred_pa = _point_adjust(y_true_cat, y_pred)
    return float(f1_score(y_true_cat, y_pred_pa, zero_division=_ZERO_DIV))


def _point_adjust(y_true, y_pred):
    """If any predicted anomaly overlaps with a true anomaly segment,
    label all points in that segment as detected."""
    y_pred_adj = y_pred.copy()
    in_anomaly = False
    seg_start = 0
    for i, label in enumerate(y_true):
        if label == 1 and not in_anomaly:
            in_anomaly = True
            seg_start = i
        elif label == 0 and in_anomaly:
            # segment ended: if any detection in [seg_start, i), fill it
            if y_pred[seg_start:i].any():
                y_pred_adj[seg_start:i] = 1
            in_anomaly = False
    if in_anomaly and y_pred[seg_start:].any():
        y_pred_adj[seg_start:] = 1
    return y_pred_adj


# VUS metrics
# Ported from https://github.com/thedatumorg/VUS, vus/utils/metrics.py
# (`RangeAUC_volume_opt`) and vus/analysis/robustness_eval.py
# (`generate_curve`). Reference: Paparrizos et al., "Volume Under the
# Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly
# Detection".


def _segments(labels):
    """Return list of (start, end) inclusive anomaly segments."""
    labels = np.asarray(labels)
    out = []
    i = 0
    n = len(labels)
    while i < n:
        if labels[i] == 0:
            i += 1
            continue
        j = i
        while j < n and labels[j] != 0:
            j += 1
        out.append((i, j - 1))
        i = j
    return out


def _extend_labels(labels, segments, window):
    """Soft-extend each anomaly segment by `window // 2` on each side with
    a sqrt fade, clipped to [0, 1]."""
    extended = labels.astype(float).copy()
    n = len(extended)
    if window == 0:
        return extended
    for s, e in segments:
        x1 = np.arange(e + 1, min(e + window // 2 + 1, n))
        if len(x1):
            extended[x1] += np.sqrt(1 - (x1 - e) / window)
        x2 = np.arange(max(s - window // 2, 0), s)
        if len(x2):
            extended[x2] += np.sqrt(1 - (s - x2) / window)
    return np.minimum(extended, 1.0)


def _merge_segments(segments, window, n):
    """Merge segments whose `window // 2` halos overlap."""
    if not segments:
        return []
    half = window // 2
    a = max(segments[0][0] - half, 0)
    merged = []
    for i in range(len(segments) - 1):
        if segments[i][1] + half < segments[i + 1][0] - half:
            merged.append((a, segments[i][1] + half))
            a = segments[i + 1][0] - half
    merged.append((a, min(segments[-1][1] + half, n - 1)))
    return merged


def _range_auc_volume(labels, score, window_size, thre=250):
    """Compute (VUS_ROC, VUS_PR) for one (labels, score) pair.

    Vectorized port of `metricor.RangeAUC_volume_opt`. Algebraic identity
    used: TP = dot(labels_ext, pred), N_labels = P + TP - dot(labels, pred).
    Threshold sweep is vectorized via a cumulative sum of labels_ext in
    descending score order. Existence count uses per-segment max-score
    plus searchsorted.
    """
    labels = np.asarray(labels)
    score = np.asarray(score, dtype=float)
    n = len(labels)
    P = float(labels.sum())
    seq = _segments(labels)

    # Constant across windows: threshold values and N_pred per threshold.
    score_sorted = -np.sort(-score)
    score_asc = score_sorted[::-1]
    thresholds = score_sorted[np.linspace(0, n - 1, thre).astype(int)]
    ks = n - np.searchsorted(score_asc, thresholds, side="left")

    # Constant across windows: TP_strict = dot(labels, pred) per threshold,
    # via cumulative sum of binary labels in descending score order.
    order = np.argsort(-score, kind="stable")
    B_cum = np.cumsum(labels[order].astype(float))
    TP_strict = B_cum[ks - 1]

    auc = np.zeros(window_size + 1)
    ap = np.zeros(window_size + 1)

    for w in range(window_size + 1):
        labels_ext = _extend_labels(labels, seq, w)
        L = _merge_segments(seq, w, n)

        TP = np.cumsum(labels_ext[order])[ks - 1]
        N_labels = P + TP - TP_strict
        P_new = (P + N_labels) / 2
        N_new = n - P_new

        # P_new >= P > 0 (labels_ext >= labels) and N_new > 0 for any non-
        # pathological input, so plain division is safe here.
        recall = np.minimum(TP / P_new, 1.0)
        fpr = (ks - TP) / N_new
        precision = TP / ks

        if L:
            max_scores = np.sort(np.array([score[s : e + 1].max() for s, e in L]))
            existence = len(L) - np.searchsorted(max_scores, thresholds, side="left")
            existence_ratio = existence / len(L)
        else:
            existence_ratio = np.zeros(thre)

        tpr = recall * existence_ratio

        tf = np.zeros((thre + 2, 2))
        tf[1 : thre + 1, 0] = tpr
        tf[1 : thre + 1, 1] = fpr
        tf[-1] = (1, 1)
        prec = np.ones(thre + 1)
        prec[1:] = precision

        auc[w] = np.dot(tf[1:, 1] - tf[:-1, 1], (tf[1:, 0] + tf[:-1, 0]) / 2)
        ap[w] = np.dot(tf[1:-1, 0] - tf[:-2, 0], prec[1:])

    return float(auc.mean()), float(ap.mean())


def _vus_per_series(y_true, y_score, slidingWindow, thre):
    """Average a chosen VUS scalar across non-empty series."""
    rocs, prs = [], []
    for yt, ys in zip(y_true, y_score):
        yt = np.asarray(yt)
        ys = np.asarray(ys)
        if yt.sum() == 0:
            continue
        roc, pr = _range_auc_volume(yt, ys, slidingWindow, thre)
        rocs.append(roc)
        prs.append(pr)
    if not rocs:
        return float("nan"), float("nan")
    return float(np.mean(rocs)), float(np.mean(prs))


def vus_roc(y_true, y_score, slidingWindow=100, thre=250):
    """Volume Under the Surface (ROC).

    Averaged per series. `slidingWindow` is the upper bound of the window
    axis for the volume integration; callers benchmarking heterogeneous
    series should pass a per-dataset value.
    """
    return _vus_per_series(y_true, y_score, slidingWindow, thre)[0]


def vus_pr(y_true, y_score, slidingWindow=100, thre=250):
    """Volume Under the Surface (PR). Averaged per series."""
    return _vus_per_series(y_true, y_score, slidingWindow, thre)[1]


# ---------------------------------------------------------------------------
# Event detection
# ---------------------------------------------------------------------------


def _iou_1d(s1, w1, s2, w2):
    s1, w1, s2, w2 = float(s1), float(w1), float(s2), float(w2)
    inter = max(0.0, min(s1 + w1, s2 + w2) - max(s1, s2))
    union = w1 + w2 - inter
    return inter / union if union > 0.0 else 0.0


def _ap_from_tp_fp(tp, fp, n_gt):
    """Area under the precision-recall step function."""
    if n_gt == 0:
        return float("nan")
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def map_iou(y_true, y_pred, iou_threshold=0.5):
    """Mean Average Precision at a 1-D IoU threshold for event detection.

    Parameters
    ----------
    y_true : list of np.ndarray (N_gt, 2+K)
        Ground-truth events per series.  Cols: [start_norm, width_norm, *one_hot].
    y_pred : list of np.ndarray (N_pred, 2+K)
        Predicted events per series.  Cols: [start_norm, width_norm, *class_scores].
        Score for class k is y_pred[i, 2+k]; confidence = per-class score.
    iou_threshold : float
        Minimum IoU to count a prediction as a true positive (default 0.5).
    """
    if not y_true:
        return float("nan")

    n_classes = y_true[0].shape[1] - 2
    aps = []

    for k in range(n_classes):
        # Collect GT boxes for class k, grouped by series index
        gt_by_series = {}
        n_gt = 0
        for i, gt in enumerate(y_true):
            boxes = [
                (row[0], row[1])
                for row in gt
                if len(gt) > 0 and np.argmax(row[2:]) == k
            ]
            gt_by_series[i] = boxes
            n_gt += len(boxes)

        # Collect all predictions for class k: (series_idx, start, width, score)
        preds = []
        for i, pred in enumerate(y_pred):
            for row in pred:
                preds.append((i, row[0], row[1], float(row[2 + k])))
        preds.sort(key=lambda x: -x[3])

        matched = {i: [False] * len(gt_by_series[i]) for i in gt_by_series}
        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))

        for j, (i, s, w, _) in enumerate(preds):
            best_iou, best_gi = 0.0, -1
            for gi, (gs, gw) in enumerate(gt_by_series.get(i, [])):
                iou = _iou_1d(s, w, gs, gw)
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_iou >= iou_threshold and best_gi >= 0 and not matched[i][best_gi]:
                tp[j] = 1.0
                matched[i][best_gi] = True
            else:
                fp[j] = 1.0

        aps.append(_ap_from_tp_fp(tp, fp, n_gt))

    valid = [ap for ap in aps if not np.isnan(ap)]
    return float(np.mean(valid)) if valid else float("nan")


# ---------------------------------------------------------------------------
# Registry: maps metric name → function
# ---------------------------------------------------------------------------

FORECASTING_METRICS = {
    "mae": mae,
    "mse": mse,
    "rmse": rmse,
    "mase": mase,
    "smape": smape,
    "crps": crps,
    "wql": wql,
    "mcis": mcis,
    "pinball": pinball,
    "skill_score_ratio": skill_score_ratio,
    "fev_sql": fev_sql,
    "fev_mase": fev_mase,
    "fev_wql": fev_wql,
}

CLASSIFICATION_METRICS = {
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "f1_weighted": f1_weighted,
}

AD_METRICS = {
    "auc_roc": auc_roc,
    "auc_pr": auc_pr,
    "f1_pa": f1_pa,
    "vus_roc": vus_roc,
    "vus_pr": vus_pr,
}

EVENT_METRICS = {
    "map_iou": map_iou,
}

ALL_METRICS = {
    **FORECASTING_METRICS,
    **CLASSIFICATION_METRICS,
    **AD_METRICS,
    **EVENT_METRICS,
    **PROTOCOL_METRICS,
}

# ---------------------------------------------------------------------------
# Direction: which metrics are better when larger
# ---------------------------------------------------------------------------
# Direction is an intrinsic property of a metric, so it is declared here next
# to the definitions — this is the single source of truth. The objective
# re-exports it and every plot imports ``is_higher_better`` from here; nothing
# redeclares this knowledge. Forecasting losses (mae/mse/rmse/mase/smape) and
# FEV error metrics (wql/sql/wape/...) are all lower-is-better and so are
# simply absent from the set below.
HIGHER_IS_BETTER = frozenset(
    {
        "accuracy",
        "balanced_accuracy",
        "f1_weighted",  # classification
        "auc_roc",
        "auc_pr",
        "f1_pa",
        "vus_roc",
        "vus_pr",  # anomaly detection
        "map_iou",  # event detection
    }
)


def is_higher_better(metric: str) -> bool:
    """Whether a larger value of ``metric`` means a better model.

    Accepts either a bare metric name (``"auc_pr"``) or a benchopt results
    column (``"objective_auc_pr"``). Unknown metrics default to
    lower-is-better, the convention for forecasting/error losses.
    """
    name = metric[len("objective_") :] if metric.startswith("objective_") else metric
    return name in HIGHER_IS_BETTER
