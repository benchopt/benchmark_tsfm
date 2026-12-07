"""Check the boards and the tables of the plots on a small synthetic table."""

import pandas as pd

from benchmark_utils.plot_utils import board_keys, board_options, board_scores
from plots.dataset_scores import Plot as DatasetScores
from plots.head_to_head import Plot as HeadToHead
from plots.leaderboard import Plot as Leaderboard
from plots.leaderboard import leaderboard_columns, leaderboard_rows

WQL, ACC = "objective_wql", "objective_balanced_accuracy"
METRIC = 7  # first metric column of the leaderboard


def _results():
    # Loss of each solver, the same on every dataset: "Best" always wins,
    # "Worst" always loses, and "ClfOnly" does not run the forecasting task.
    loss = {"Best": 1.0, "SeasonalNaive": 2.0, "Worst": 3.0, "ClfOnly": 1.5}
    return pd.DataFrame(
        {
            "solver_name": solver,
            "dataset_name": dataset,
            "time": 1.0,
            # Accuracy is higher-is-better: flip the loss.
            col: loss[solver] if col == WQL else 1 / loss[solver],
        }
        for col, datasets in {WQL: ["F1", "F2", "F3"], ACC: ["C1", "C2", "C3"]}.items()
        for dataset in datasets
        for solver in loss
        if (solver, col) != ("ClfOnly", WQL)
    )


def _metric(rows):
    return {r[1]: r[METRIC] for r in rows}


def test_leaderboards():
    df = _results()
    assert board_keys(df) == ["overall", "forecasting", "classification"]
    # ClfOnly did not run every task: it is only ranked on its own.
    assert "ClfOnly" not in board_scores(df, "overall")[0].index
    for key in board_keys(df):
        rows = Leaderboard().plot(df, key)
        assert len(rows[0]) == len(Leaderboard().get_metadata(df, key)["columns"])
        names = [r[1] for r in rows]
        assert names[0] == "Best" and names[-1] == "Worst"
        # The baseline is in italics, at Elo 1000.
        assert rows[names.index("*SeasonalNaive*")][2] == 1000

    # Forecasting metrics are relative to the baseline, lower is better.
    assert leaderboard_columns(df, "forecasting")[METRIC] == "rWQL ↓"
    assert _metric(leaderboard_rows(df, "forecasting")) == {
        "Best": 0.5, "*SeasonalNaive*": 1, "Worst": 1.5
    }


def test_head_to_head_and_dataset_scores():
    df = _results()
    columns = HeadToHead().get_metadata(df, "overall")["columns"]
    assert columns == ["Model", "Best", "SeasonalNaive", "Worst"]
    # Share of the datasets where the row beats the column.
    assert HeadToHead().plot(df, "overall")[0] == ["Best", None, 1, 1]

    # "dataset (metric ↑)" is parsed back by html/leaderboard.mako.html.
    columns = DatasetScores().get_metadata(df, "overall")["columns"]
    assert columns[1] == "F1 (WQL ↓)" and columns[-1] == "C3 (Bal. Acc ↑)"
    assert DatasetScores().plot(df, "overall")[0] == ["Best", 1, 1, 1, 1, 1, 1]


def test_failed_run_scores_worst():
    df = _results()
    df = df[(df["solver_name"] != "Best") | (df["dataset_name"] != "C1")]
    # The failed dataset is kept, and shown as such.
    assert DatasetScores().plot(df, "classification")[0] == ["Best", "failed", 1, 1]
    # In the metric, it counts as the worst score of C1 (1/3), with a star.
    metric = _metric(leaderboard_rows(df, "classification"))
    assert metric["Best"] == "0.7778*" and metric["Worst"] == 0.3333


def test_dataset_without_the_primary_metric():
    df = _results()
    # Like Enedis: forecasting datasets that report MAE but no WQL.
    other = df[df[WQL].notna()].rename(columns={WQL: "objective_mae"})
    other = other.assign(dataset_name="E" + other["dataset_name"])
    df = pd.concat([df, other], ignore_index=True)

    scores, metric_of, _ = board_scores(df, "forecasting")
    assert list(scores.columns) == ["EF1", "EF2", "EF3", "F1", "F2", "F3"]
    assert metric_of["F1"] == (WQL, "WQL")
    assert metric_of["EF1"] == ("objective_mae", "MAE")
    # Each metric is aggregated over the datasets that report it.
    columns = leaderboard_columns(df, "forecasting")
    assert columns[METRIC:METRIC + 2] == ["rWQL ↓", "rMAE ↓"]


def test_relative_metric_has_the_same_baseline_on_every_board():
    df = _results()
    # Like SeasonalNaive, a baseline that only runs the forecasting task is
    # not on the overall board, but its metrics are still relative to it.
    df = df[(df["solver_name"] != "SeasonalNaive") | df[WQL].notna()]
    assert leaderboard_columns(df, "overall")[METRIC] == "rWQL ↓"
    assert _metric(leaderboard_rows(df, "overall")) == {"Best": 0.5, "Worst": 1.5}
    # Without any baseline, the metric is the plain mean.
    df = df[df["solver_name"] != "SeasonalNaive"]
    assert leaderboard_columns(df, "forecasting")[METRIC] == "WQL ↓"


def test_no_board():
    df = _results()
    df = df[df["solver_name"] == "Best"]
    # A plot option cannot be empty: the plots show the empty overall board.
    assert board_keys(df) == [] and board_options(df) == ["overall"]
    for plot in (Leaderboard(), HeadToHead(), DatasetScores()):
        assert plot.plot(df, "overall") == []
        assert plot.get_metadata(df, "overall")["columns"]
