"""Leaderboard of a board: the models ranked by Elo, see ``leaderboard_rows``.

A board per task, with Elo on the metric of each dataset, and the overall one:
the models that ran every task, on all the datasets.
"""

import numpy as np
import pandas as pd
from benchopt import BasePlot

from benchmark_utils.elo import N_BOOTSTRAP, _elo_table, _find_baseline
from benchmark_utils.metrics import is_higher_better
from benchmark_utils.plot_utils import (
    TASKS,
    _loss,
    arrow,
    board_options,
    board_scores,
    pivot,
    win_rates,
)


def _num(x, digits=4):
    return None if pd.isna(x) or np.isinf(x) else round(float(x), digits)


def _aggregate(values, baseline, higher):
    """Mean over the datasets, or geometric mean of the ratio to ``baseline``.

    A failed run, or a leaked one (inf), gets the worst score of the other
    solvers on its dataset. Returns the aggregates and the solvers with such
    a run, whose aggregate is starred.
    """
    if baseline is not None:
        # The datasets where the baseline itself failed have no ratio.
        ref = values.loc[baseline]
        values = values.loc[:, np.isfinite(ref) & (ref > 0)]
    failed = ~np.isfinite(values)
    values = values.mask(failed)
    values = values.fillna(values.min() if higher else values.max())
    if baseline is None:
        return values.mean(axis=1), failed.any(axis=1)
    # A perfect score is not a failure: log(0) = -inf gives a mean of 0.
    with np.errstate(divide="ignore"):
        ratio = np.log(values / values.loc[baseline])
    return np.exp(ratio.mean(axis=1)), failed.any(axis=1)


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
    the geometric mean relative to the baseline of the task for relative
    tasks. A metric with a ``*`` counts the worst score of the other solvers
    on the datasets where the solver failed, see ``_aggregate``. The name of
    the Elo anchor, which sits at Elo 1000, is in italics.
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
    anchor = _find_baseline(list(scores.index))
    run = df[df["dataset_name"].isin(scores.columns)]
    predict = run.get("objective_predict_time", 0)
    time = (run["time"] + pd.Series(predict, index=run.index).fillna(0)).groupby(
        run["solver_name"]
    ).median()
    metrics = [
        _aggregate(pivot(df, col)[datasets], baseline, is_higher_better(col))
        for _, col, datasets, baseline in columns
    ]
    n = len(scores)
    return [
        [
            rank,
            f"*{s}*" if s == anchor else s,
            *[_num(table.loc[s, c], 1) for c in ("elo", "ci_low", "ci_high")],
            _num(wins.loc[s].sum() / (n - 1)),
            _num(ranks[s], 2),
            *[f"{_num(m[s])}*" if f.get(s) else _num(m.get(s)) for m, f in metrics],
            _num(time.get(s)),
        ]
        for rank, s in enumerate(table.index, start=1)
    ]


class Plot(BasePlot):
    """Leaderboard of a board: Elo, win rate, average rank and metrics."""

    name = "Leaderboard"
    type = "table"
    options = {"task": board_options}

    def plot(self, df, task):
        return leaderboard_rows(df, task)

    def get_metadata(self, df, task):
        label = TASKS[task][0] if task in TASKS else "Overall"
        return {
            "title": f"{label} leaderboard — Elo (BT-MLE, bootstrap N={N_BOOTSTRAP})",
            "columns": leaderboard_columns(df, task),
        }
