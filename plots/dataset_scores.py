"""Scores per dataset: mean over the repetitions, in the metric of each dataset."""

import numpy as np
from benchopt import BasePlot

from benchmark_utils.plot_utils import arrow, board_options, board_scores


class Plot(BasePlot):
    """Score of each model of a board on each of its datasets."""

    name = "Scores per dataset"
    type = "table"
    options = {"task": board_options}

    def plot(self, df, task):
        board = board_scores(df, task)
        if board is None:
            return []
        return [
            [s, *["failed" if np.isinf(v) else round(float(v), 4) for v in row]]
            for s, row in zip(board[0].index, board[0].to_numpy())
        ]

    def get_metadata(self, df, task):
        board = board_scores(df, task)
        datasets, metric_of = ([], {}) if board is None else board[:2]
        return {
            "title": f"Scores per dataset ({task}) — mean over the repetitions",
            # "dataset (metric ↑)", parsed back by html/leaderboard.mako.html.
            "columns": ["Model", *[
                f"{d} ({metric_of[d][1]} {arrow(metric_of[d][0])})"
                for d in datasets  # the columns of the scores
            ]],
        }
