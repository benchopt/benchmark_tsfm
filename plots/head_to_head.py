"""Head to head: share of the datasets on which the row model beats the column."""

from benchopt import BasePlot

from benchmark_utils.plot_utils import board_options, board_scores, win_rates


class Plot(BasePlot):
    """Pairwise win rates of the models of a board, ties count as half a win."""

    name = "Head to head"
    type = "table"
    options = {"task": board_options}

    def plot(self, df, task):
        board = board_scores(df, task)
        if board is None:
            return []
        wins = win_rates(*board[:2])
        # Strongest models first.
        wins = wins.loc[wins.sum(axis=1).sort_values(ascending=False).index]
        return [
            [s, *[None if s == o else round(w, 3) for o, w in wins.loc[s].items()]]
            for s in wins.index
        ]

    def get_metadata(self, df, task):
        board = board_scores(df, task)
        return {
            "title": f"Head to head ({task}) — share of the datasets on which "
            "the row model beats the column model",
            "columns": ["Model", *([] if board is None else board[0].index)],
        }
