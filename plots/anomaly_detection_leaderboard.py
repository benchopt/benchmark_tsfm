"""Anomaly detection leaderboard: the models ranked by Elo, see ``leaderboard_rows``.

Elo on AUC-PR. The metrics are the mean across the datasets.
"""

from benchopt import BasePlot

from benchmark_utils.elo import ELO_ANCHOR, N_BOOTSTRAP
from benchmark_utils.plot_utils import leaderboard_columns, leaderboard_rows


class Plot(BasePlot):
    """Anomaly detection leaderboard: Elo, win rate, average rank and metrics."""

    name = "Anomaly detection leaderboard"
    type = "table"
    options = {}

    def plot(self, df):
        return leaderboard_rows(df, "anomaly_detection")

    def get_metadata(self, df):
        return {
            "title": (
                f"Anomaly detection leaderboard — Elo (BT-MLE, "
                f"bootstrap N={N_BOOTSTRAP}, "
                f"baseline in italics = {ELO_ANCHOR:.0f})"
                " + mean metrics across datasets"
            ),
            "columns": leaderboard_columns(df, "anomaly_detection"),
        }
