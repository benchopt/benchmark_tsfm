"""Boards shared by the benchopt plots.

Per task of ``TASKS``, and overall, a "board" holds the score of each solver
on each dataset. The tables of the plots (``plots/leaderboard.py``,
``plots/head_to_head.py``, ``plots/dataset_scores.py``) rank the solvers on
it, and the leaderboard page (``html/leaderboard.mako.html``) is rendered from
these tables only.
"""

import functools

import numpy as np
import pandas as pd

from benchmark_utils.elo import _find_baseline
from benchmark_utils.metrics import is_higher_better


def _pairwise_wins(mat: np.ndarray) -> np.ndarray:
    """W[i, j] = # datasets where solver i beats j (lower is better), ties = 0.5."""
    a, b = mat[:, None, :], mat[None, :, :]  # (k, k, N)
    W = (a < b).sum(axis=-1) + (a == b).sum(axis=-1) * 0.5
    np.fill_diagonal(W, 0.0)
    return W

# key: (label, [(results column, label)], metrics relative to the baseline).
# The first metric ranks the solvers. Direction comes from is_higher_better.
TASKS = {
    "forecasting": (
        "Forecasting",
        [
            ("objective_wql", "rWQL"),
            ("objective_sql", "rSQL"),
            ("objective_mase", "rMASE"),
            ("objective_wape", "rWAPE"),
            ("objective_mae", "rMAE"),
            ("objective_mse", "rMSE"),
            ("objective_smape", "rSMAPE"),
        ],
        True,
    ),
    "classification": (
        "Classification",
        [
            ("objective_balanced_accuracy", "Bal. Acc"),
            ("objective_accuracy", "Accuracy"),
            ("objective_f1_weighted", "F1 weighted"),
        ],
        False,
    ),
    "anomaly_detection": (
        "Anomaly detection",
        [
            ("objective_auc_pr", "AUC-PR"),
            ("objective_auc_roc", "AUC-ROC"),
            ("objective_f1_pa", "F1-PA"),
        ],
        False,
    ),
}


def _per_frame(func):
    """Cache ``func(df, *args)`` for the last ``df`` it was called with.

    benchopt hands the same results to every plot, and each of them asks for
    the same boards. The cache is keyed on the identity of ``df``: do not
    modify ``df`` nor the returned values in place.
    """
    last = [None, {}]

    @functools.wraps(func)
    def cached(df, *args):
        if last[0] is not df:
            last[:] = [df, {}]
        if args not in last[1]:
            last[1][args] = func(df, *args)
        return last[1][args]

    return cached


@_per_frame
def pivot(df, col):
    """Solvers × datasets mean of ``col`` over the repetitions.

    Without the datasets, and the solvers, that never report ``col``.
    """
    return df.pivot_table(
        index="solver_name", columns="dataset_name", values=col, aggfunc="mean"
    )


def arrow(col):
    return "↑" if is_higher_better(col) else "↓"


@_per_frame
def _task_scores(df, key):
    """``(scores, metric_of, columns)`` of the task ``key``, None without data.

    scores : DataFrame, solvers × datasets
        Score of each solver on each dataset, in the dataset's own metric. A
        solver that failed on a dataset gets the worst score there: -inf if
        higher is better, +inf otherwise (exported as None, "failed").
    metric_of : dict
        ``{dataset: (results column, label)}`` of the metric of each dataset:
        the first metric of the task that the dataset reports.
    columns : list of (label, results column, datasets, baseline)
        Metric columns of the leaderboard, each aggregated over the
        ``datasets`` reporting it, relative to the solver ``baseline`` if it
        is not None.
    """
    _, metrics, relative = TASKS[key]
    pivots = {col: pivot(df, col) for col, _ in metrics if col in df}
    pivots = {col: p for col, p in pivots.items() if p.size}
    metric_of = {}
    for col, label in metrics:
        for dataset in pivots.get(col, ()):
            # Per dataset, the raw metric is shown: drop the "r" of "relative".
            metric_of.setdefault(dataset, (col, label[1:] if relative else label))
    if not metric_of:
        return None
    scores = pd.DataFrame(
        {d: pivots[col][d] for d, (col, _) in sorted(metric_of.items())}
    ).rename_axis(index="solver_name", columns="dataset_name")
    scores = scores.fillna(
        {d: -np.inf if is_higher_better(metric_of[d][0]) else np.inf for d in scores}
    )
    # The baseline of the relative metrics is looked for among all the solvers
    # of the task, so that a metric means the same on every board.
    baseline = _find_baseline(list(scores.index)) if relative else None
    columns = []
    for col, label in metrics:
        if col not in pivots:
            continue
        ref = baseline if baseline in pivots[col].index else None
        # Without a baseline, the metric is the plain mean: no "r".
        label = label[1:] if relative and ref is None else label
        columns.append((label, col, list(pivots[col].columns), ref))
    return scores, metric_of, columns


@_per_frame
def board_scores(df, key):
    """``(scores, metric_of, columns)`` of a board, None without enough data.

    ``key`` is a task of ``TASKS`` or "overall": the solvers that ran every
    task, on all their datasets, with the primary metric of each task. See
    ``_task_scores``.
    """
    if key == "overall":
        tasks = [k for k in TASKS if board_scores(df, k) is not None]
        if len(tasks) < 2:
            return None
        parts = [_task_scores(df, k) for k in tasks]
        scores = pd.concat([p[0] for p in parts], axis=1).dropna(axis=0, how="any")
        metric_of = {d: m for p in parts for d, m in p[1].items()}
        columns = [p[2][0] for p in parts]
    else:
        task = _task_scores(df, key)
        if task is None:
            return None
        scores, metric_of, columns = task
    # All-tied datasets carry no information on the ranking.
    scores = scores.loc[:, scores.nunique() > 1]
    if scores.shape[0] < 2 or scores.shape[1] < 2:
        return None
    return scores, metric_of, columns


def board_keys(df):
    """Keys of the boards with enough data, overall first."""
    return [k for k in ["overall", *TASKS] if board_scores(df, k) is not None]


def board_options(df):
    """``board_keys`` as the values of a plot option, which cannot be empty.

    Without any board, the plots show the empty overall one.
    """
    return board_keys(df) or ["overall"]


def _loss(scores, metric_of):
    """``scores`` with lower is better everywhere."""
    higher = [is_higher_better(metric_of[d][0]) for d in scores.columns]
    return scores * np.where(higher, -1, 1)


def win_rates(scores, metric_of):
    """Solvers × solvers share of the datasets where the row beats the column."""
    loss = _loss(scores, metric_of)
    return pd.DataFrame(
        _pairwise_wins(loss.to_numpy()) / scores.shape[1],
        index=scores.index,
        columns=scores.index,
    )
