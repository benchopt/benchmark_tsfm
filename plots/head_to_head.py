"""Head to head: share of the datasets on which the row model beats the column."""

from benchopt import BasePlot

from benchmark_utils.plot_utils import board_keys, board_scores, win_rates


class Plot(BasePlot):
    """Pairwise win rates of the models of a board, ties count as half a win."""

    name = "Head to head"
    type = "table"
    options = {"task": board_keys}

    def plot(self, df, task):
        wins = win_rates(*board_scores(df, task)[:2])
        # Strongest models first.
        wins = wins.loc[wins.sum(axis=1).sort_values(ascending=False).index]
        return [
            [s, *[None if s == o else round(w, 3) for o, w in wins.loc[s].items()]]
            for s in wins.index
        ]

    def get_metadata(self, df, task):
        models = board_scores(df, task)[0].index
        return {
            "title": f"Head to head ({task}) — share of the datasets on which "
            "the row model beats the column model",
            "columns": ["Model", *models],
        }
