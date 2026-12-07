"""Leaderboards shared by the benchopt plots.

Per task of ``TASKS``, and overall, a "board" ranks the solvers by Elo, with
their aggregated metrics, pairwise win rates and per-dataset scores. The
tables of the plots (``plots/*leaderboard.py``, ``plots/head_to_head.py``,
``plots/dataset_scores.py``) show it, and the leaderboard page
(``html/leaderboard.mako.html``) is rendered from these tables only.
"""

import numpy as np
import pandas as pd

from benchmark_utils.elo import _elo_table, _find_baseline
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


def pivot(df, col):
    """Solvers × datasets mean of ``col`` over the repetitions."""
    return df.pivot_table(
        index="solver_name", columns="dataset_name", values=col, aggfunc="mean"
    )


def elo_scores(df, col):
    """Solvers × datasets ``col``, lower is better, or None without enough data."""
    if col not in df.columns:
        return None
    scores = pivot(df, col)

    # For higher-is-better metrics, negate so that _pairwise_wins
    # (which treats lower as better) computes wins correctly.
    if is_higher_better(col):
        scores = -scores

    # Strict clean: drop datasets where any solver is NaN (Elo needs
    # complete games), then drop all-tied datasets (variance == 0).
    scores = scores.loc[:, scores.notna().all(axis=0)]
    if scores.shape[1] > 0:
        scores = scores.loc[:, scores.var(axis=0, skipna=False) > 0]
    if scores.shape[0] < 2 or scores.shape[1] < 2:
        return None

    return scores


def _num(x, digits=4):
    return None if pd.isna(x) or np.isinf(x) else round(float(x), digits)


def _aggregate(values, baseline):
    """Mean over the datasets, or geometric mean of the ratio to ``baseline``."""
    if baseline is None:
        return values.mean(axis=1)
    ratio = values / values.loc[baseline]
    return np.exp(np.log(ratio.where(ratio > 0)).mean(axis=1))


def arrow(col):
    return "↑" if is_higher_better(col) else "↓"


def _task_scores(df, key):
    """``(scores, metric_of, columns)`` of the task ``key``, None without data.

    scores : DataFrame, solvers × datasets
        Score of each solver on each dataset, in the dataset's own metric. A
        solver that failed on a dataset gets the worst score there: -inf if
        higher is better, +inf otherwise (exported as None, "failed").
    metric_of : dict
        ``{dataset: (results column, label)}`` of the metric of each dataset.
    columns : list of (label, results column, datasets, relative)
        Metric columns of the leaderboard, each aggregated over ``datasets``.
    """
    _, metrics, relative = TASKS[key]
    primary, primary_label = metrics[0]
    if primary not in df or df[primary].isna().all():
        return None
    scores = pivot(df, primary).fillna(-np.inf if is_higher_better(primary) else np.inf)
    # Per dataset, the raw metric is shown: drop the "r" of "relative".
    raw_label = primary_label[1:] if relative else primary_label
    metric_of = {d: (primary, raw_label) for d in scores.columns}
    columns = [
        (lab, col, list(scores.columns), relative) for col, lab in metrics if col in df
    ]
    return scores, metric_of, columns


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


def leaderboard_columns(df, key):
    """Header of ``leaderboard_rows``."""
    board = board_scores(df, key)
    metrics = [] if board is None else board[2]
    return [
        "Rank", "Model", "Elo ↑", "Elo CI low", "Elo CI high", "Win rate ↑",
        "Avg. rank ↓", *[f"{lab} {arrow(col)}" for lab, col, _, _ in metrics],
        "Runtime (s) ↓",
    ]


def leaderboard_rows(df, key):
    """Rows of the leaderboard of a board, sorted by Elo, [] without data.

    Rank | Model | Elo, 95% CI | win rate | average rank over the datasets |
    metrics | median runtime. The metrics are the mean over the datasets, or
    the geometric mean relative to the baseline for relative tasks. The name of
    the baseline, which sits at Elo 1000, is in italics.
    """
    board = board_scores(df, key)
    if board is None:
        return []
    scores, metric_of, columns = board
    loss = _loss(scores, metric_of)
    table, _ = _elo_table(loss)
    table = table.set_index("name")
    wins = win_rates(scores, metric_of)
    ranks = loss.rank(axis=0).mean(axis=1)
    baseline = _find_baseline(list(scores.index))
    run = df[df["dataset_name"].isin(scores.columns)]
    predict = run.get("objective_predict_time", 0)
    time = (run["time"] + pd.Series(predict, index=run.index).fillna(0)).groupby(
        run["solver_name"]
    ).median()
    metrics = [
        _aggregate(
            pivot(df, col).reindex(index=scores.index, columns=datasets),
            baseline if relative else None,
        )
        for _, col, datasets, relative in columns
    ]
    n = len(scores)
    return [
        [
            rank,
            f"*{s}*" if s == baseline else s,
            *[_num(table.loc[s, c], 1) for c in ("elo", "ci_low", "ci_high")],
            _num(wins.loc[s].sum() / (n - 1)),
            _num(ranks[s], 2),
            *[_num(m[s]) for m in metrics],
            _num(time.get(s)),
        ]
        for rank, s in enumerate(table.index, start=1)
    ]
