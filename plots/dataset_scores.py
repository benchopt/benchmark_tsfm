"""Scores per dataset: mean over the repetitions, in the metric of each dataset."""

import numpy as np
from benchopt import BasePlot

from benchmark_utils.plot_utils import arrow, board_keys, board_scores


class Plot(BasePlot):
    """Score of each model of a board on each of its datasets."""

    name = "Scores per dataset"
    type = "table"
    options = {"task": board_keys}

    def plot(self, df, task):
        scores = board_scores(df, task)[0]
        return [
            [s, *["failed" if np.isinf(v) else round(float(v), 4) for v in row]]
            for s, row in zip(scores.index, scores.to_numpy())
        ]

    def get_metadata(self, df, task):
        scores, metric_of, _ = board_scores(df, task)
        return {
            "title": f"Scores per dataset ({task}) — mean over the repetitions",
            # "dataset (metric ↑)", parsed back by html/leaderboard.mako.html.
            "columns": ["Model", *[
                f"{d} ({metric_of[d][1]} {arrow(metric_of[d][0])})"
                for d in scores.columns
            ]],
        }
