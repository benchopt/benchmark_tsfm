"""Forecasting leaderboard: the models ranked by Elo, see ``leaderboard_rows``.

Elo on WQL. The metrics are the geometric mean of (model / Seasonal Naive)
across the datasets, lower is better.
"""

from benchopt import BasePlot

from benchmark_utils.elo import ELO_ANCHOR, N_BOOTSTRAP
from benchmark_utils.plot_utils import leaderboard_columns, leaderboard_rows


class Plot(BasePlot):
    """Forecasting leaderboard: Elo, win rate, average rank and metrics."""

    name = "Forecasting leaderboard"
    type = "table"
    options = {}

    def plot(self, df):
        return leaderboard_rows(df, "forecasting")

    def get_metadata(self, df):
        return {
            "title": (
                f"Forecasting leaderboard — Elo (BT-MLE, bootstrap N={N_BOOTSTRAP}, "
                f"baseline in italics = {ELO_ANCHOR:.0f})"
                " + geometric mean of (model / Seasonal Naive) per metric"
            ),
            "columns": leaderboard_columns(df, "forecasting"),
        }
