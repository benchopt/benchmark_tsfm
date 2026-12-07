"""Overall leaderboard: the models ranked by Elo, see ``leaderboard_rows``.

The models that ran every task, on all the datasets, each judged with the
primary metric of its task.
"""

from benchopt import BasePlot

from benchmark_utils.elo import ELO_ANCHOR, N_BOOTSTRAP
from benchmark_utils.plot_utils import leaderboard_columns, leaderboard_rows


class Plot(BasePlot):
    """Overall leaderboard: Elo, win rate, average rank and metrics."""

    name = "General leaderboard"
    type = "table"
    options = {}

    def plot(self, df):
        return leaderboard_rows(df, "overall")

    def get_metadata(self, df):
        return {
            "title": (
                f"Overall leaderboard — Elo (BT-MLE, bootstrap N={N_BOOTSTRAP}, "
                f"baseline in italics = {ELO_ANCHOR:.0f})"
                " + primary metric of each task"
            ),
            "columns": leaderboard_columns(df, "overall"),
        }
