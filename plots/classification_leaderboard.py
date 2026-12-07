"""Classification leaderboard: the models ranked by Elo, see ``leaderboard_rows``.

Elo on balanced accuracy. The metrics are the mean across the datasets.
"""

from benchopt import BasePlot

from benchmark_utils.elo import ELO_ANCHOR, N_BOOTSTRAP
from benchmark_utils.plot_utils import leaderboard_columns, leaderboard_rows


class Plot(BasePlot):
    """Classification leaderboard: Elo, win rate, average rank and metrics."""

    name = "Classification leaderboard"
    type = "table"
    options = {}

    def plot(self, df):
        return leaderboard_rows(df, "classification")

    def get_metadata(self, df):
        return {
            "title": (
                f"Classification leaderboard — Elo (BT-MLE, bootstrap N={N_BOOTSTRAP}, "
                f"baseline in italics = {ELO_ANCHOR:.0f})"
                " + mean metrics across datasets"
            ),
            "columns": leaderboard_columns(df, "classification"),
        }
