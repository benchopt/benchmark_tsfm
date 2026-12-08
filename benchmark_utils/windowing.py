"""Rolling-window utilities for forecasting evaluation.

`make_forecasting_splits` returns the full series alongside per-series
cutoff indexes and target horizons. This shape matches the batched
adapter contract: a forecaster gets the whole history per series plus
the list of cutoffs at which it should forecast.

Outputs
-------
series_full     : List[np.ndarray (T_i, C)]
cutoff_indexes  : List[List[int]] — for each series, the timestep
                  indexes at which a forecast starts (i.e. ``x[:cutoff]``
                  is the history available to the model).
targets         : List[np.ndarray (n_cutoffs_i, prediction_length, C)]
                  ground-truth windows aligned with cutoff_indexes.
"""

from typing import List, Optional, Tuple

import numpy as np

from benchmark_utils.covariates import Covariates

# Shortest history to forecast from, as fev-bench's m5_1M task.
MIN_CONTEXT = 6


def impute_nan(series: np.ndarray, history_end: int | None = None) -> np.ndarray:
    """Impute NaN as gluonts LastValueImputation: forward-fill, flat-fill
    leading NaNs with the first valid value, 0.0 for all-NaN channels.

    Leading NaNs get 0.0 when the first valid value is not before
    ``history_end``, so no held-out target leaks into a history.

    Parameters
    ----------
    series : np.ndarray (T, C)
        One series, time first.
    history_end : int or None
        Index of the earliest evaluation cutoff; the whole series if None.

    Returns
    -------
    np.ndarray (T, C)
        ``series`` itself when it has no NaN, else an imputed copy.
    """
    if not np.isnan(series).any():
        return series
    series = series.copy()
    for c in range(series.shape[1]):
        col = series[:, c]
        nan = np.isnan(col)
        if not nan.any() or nan.all():
            if nan.all():
                col[:] = 0.0
            continue
        idx = np.where(nan, 0, np.arange(len(col)))
        np.maximum.accumulate(idx, out=idx)
        col[nan] = col[idx[nan]]
        first = int(np.argmax(~nan))
        observed = history_end is None or first < history_end
        col[:first] = col[first] if observed else 0.0
    return series


def window_contexts(
    series_list: List[np.ndarray],
    cutoff_indexes: List[List[int]],
    nan_masks: Optional[List[np.ndarray]] = None,
) -> List[np.ndarray]:
    """History ``x[:cutoff]`` of each window, flattened series-major then
    cutoff-minor, with NaN put back where ``nan_masks`` marks an imputed
    value. Views of the series, or of one NaN-restored copy per series.

    Parameters
    ----------
    series_list : list of np.ndarray (T_i, C)
        The full series, imputed.
    cutoff_indexes : list of list of int
        For each series, the timesteps at which a window starts.
    nan_masks : list of np.ndarray (T_i, C) of bool, or None
        NaN locations of the series before imputation.

    Returns
    -------
    list of np.ndarray (cutoff, C)
    """
    if nan_masks is None:
        nan_masks = [None] * len(series_list)
    contexts = []
    for series, cutoffs, mask in zip(series_list, cutoff_indexes, nan_masks):
        series = np.asarray(series)
        if mask is not None and mask.any():
            series = np.where(mask, np.nan, series)
        contexts.extend(series[:cutoff] for cutoff in cutoffs)
    return contexts


def window_row_index(cutoff_indexes: List[List[int]]) -> np.ndarray:
    """(series index, window index counted from the series end, 0 = last
    window) of each window, flattened series-major then cutoff-minor.

    Returns
    -------
    np.ndarray (M, 2) of int64
    """
    return np.array(
        [
            (i, len(cutoffs) - 1 - rank)
            for i, cutoffs in enumerate(cutoff_indexes)
            for rank in np.argsort(np.argsort(cutoffs))
        ],
        dtype=np.int64,
    ).reshape(-1, 2)


def windows_by_distance_to_end(
    series_list: List[np.ndarray], cutoff_indexes: List[List[int]]
) -> List[np.ndarray]:
    """Group the windows by their distance to the series end, so a group
    holds at most one window per series.

    Parameters
    ----------
    series_list : list of np.ndarray (T_i, C)
        The full series.
    cutoff_indexes : list of list of int
        For each series, the timesteps at which a window starts.

    Returns
    -------
    list of np.ndarray of int
        One array per distance, sorted by distance, of indexes into the
        windows flattened series-major then cutoff-minor.
    """
    dist = np.array(
        [
            len(series) - cutoff
            for series, cutoffs in zip(series_list, cutoff_indexes)
            for cutoff in cutoffs
        ]
    )
    return [np.flatnonzero(dist == d) for d in np.unique(dist)]


def make_forecasting_splits(
    series_list: List[np.ndarray],
    prediction_length: int,
    n_windows: int = 1,
    stride: Optional[int] = None,
    min_context: int = MIN_CONTEXT,
) -> Tuple[List[np.ndarray], List[List[int]], List[np.ndarray]]:
    """Create rolling-window evaluation cutoffs from a list of time series.

    Parameters
    ----------
    series_list : list of np.ndarray (T_i, C)
        The full series, time first.
    prediction_length : int
    n_windows : int
        Number of rolling evaluation windows per series.
    stride : int or None
        Step between consecutive prediction points.
        Defaults to ``prediction_length`` (non-overlapping).
    min_context : int
        Minimum context length required before the first prediction point.
        Windows with a shorter history are skipped.
    """
    if stride is None:
        stride = prediction_length

    series_full: List[np.ndarray] = []
    cutoff_indexes: List[List[int]] = []
    targets: List[np.ndarray] = []

    for ts in series_list:
        ts = np.asarray(ts)
        T = ts.shape[0]
        cutoffs: List[int] = []
        ys: List[np.ndarray] = []
        for w in range(n_windows):
            pred_end = T - (n_windows - 1 - w) * stride
            pred_start = pred_end - prediction_length
            if pred_start < min_context or pred_end > T:
                continue
            cutoffs.append(pred_start)
            ys.append(ts[pred_start:pred_end])
        if not cutoffs:
            continue
        series_full.append(ts)
        cutoff_indexes.append(cutoffs)
        targets.append(np.stack(ys, axis=0))  # (n_cutoffs, H, C)

    return series_full, cutoff_indexes, targets


def build_forecasting_data(
    series_list: List[np.ndarray],
    prediction_length: int,
    n_windows: int = 1,
    debug: bool = False,
    min_context: int = MIN_CONTEXT,
    covariates: Optional[Covariates] = None,
) -> dict:
    """Build the shared train/test split fields of a forecasting data dict.

    Keeps everything but the last ``prediction_length * n_windows`` steps
    of each series as training context, then delegates the evaluation
    windows to :func:`make_forecasting_splits` (a single window in debug
    mode). Windows with fewer than ``min_context`` history steps are skipped,
    and series with no window left are dropped.

    NaN targets are imputed with :func:`impute_nan` and their locations
    returned as ``nan_mask``, for the metrics to skip.

    ``y_train`` is ``None``: forecasting is self-supervised, so solvers
    that fine-tune carve their own (context, target) windows out of
    ``X_train`` — handing out a fixed pair would either leak the test
    windows or duplicate a slice of ``X_train``.

    Parameters
    ----------
    series_list : list of np.ndarray (T_i, C)
        The full series, time first, possibly with NaN.
    prediction_length : int
    n_windows : int
        Number of rolling evaluation windows per series.
    debug : bool
        If True, keep a single window per series.
    min_context : int
        Minimum history before a window.
    covariates : Covariates or None
        Covariates of every series of ``series_list``.

    Returns
    -------
    dict
        ``X_train``, ``y_train``, ``X_test``, ``y_test`` and
        ``cutoff_indexes``, plus ``covariates`` of the kept series when given
        and ``nan_mask`` when a target has NaN.
    """
    test_len = prediction_length * n_windows
    kept = [
        i
        for i, ts in enumerate(series_list)
        if ts.shape[0] >= prediction_length + min_context
    ]
    nan_mask = [np.isnan(series_list[i]) for i in kept]
    # Every cutoff lies at or after the start of the test span.
    full_series = [
        impute_nan(series_list[i], max(1, series_list[i].shape[0] - test_len))
        for i in kept
    ]
    X_train = [ts[: max(1, ts.shape[0] - test_len)] for ts in full_series]

    if not full_series:
        raise ValueError("All series are shorter than prediction_length.")

    X_test, cutoff_indexes, y_test = make_forecasting_splits(
        full_series,
        prediction_length=prediction_length,
        n_windows=1 if debug else n_windows,
        min_context=min_context,
    )
    data = dict(
        X_train=X_train,
        y_train=None,
        X_test=X_test,
        y_test=y_test,
        cutoff_indexes=cutoff_indexes,
    )
    if covariates is not None:
        data["covariates"] = covariates.select(kept)
    if any(m.any() for m in nan_mask):
        data["nan_mask"] = nan_mask
    return data
