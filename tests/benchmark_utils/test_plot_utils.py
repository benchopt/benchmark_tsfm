"""Check the leaderboard tables on a small synthetic table."""

import numpy as np
import pandas as pd

from benchmark_utils.plot_utils import (
    board_keys,
    board_options,
    board_scores,
    win_rates,
)
from plots.leaderboard import leaderboard_columns, leaderboard_rows


def _results():
    rng = np.random.default_rng(0)
    # Skill of each solver: "Best" always wins, "Worst" always loses.
    skill = {"Best": 0.0, "SeasonalNaive": 1.0, "Worst": 2.0, "ClfOnly": 0.5}
    tasks = {
        "objective_wql": ["F1", "F2", "F3"],
        "objective_balanced_accuracy": ["C1", "C2", "C3"],
    }
    rows = []
    for col, datasets in tasks.items():
        for dataset in datasets:
            for solver, s in skill.items():
                if solver == "ClfOnly" and col == "objective_wql":
                    continue
                loss = 1 + s + rng.uniform(0, 0.1)
                rows.append(
                    {
                        "solver_name": solver,
                        "dataset_name": dataset,
                        "time": 1.0 + s,
                        # Accuracy is higher-is-better: flip the loss.
                        col: loss if col == "objective_wql" else 1 / loss,
                    }
                )
    return pd.DataFrame(rows)


def test_leaderboards():
    df = _results()
    assert board_keys(df) == ["overall", "forecasting", "classification"]
    assert leaderboard_rows(df, "anomaly_detection") == []
    # ClfOnly did not run every task: it is only ranked on its own.
    assert len(board_scores(df, "overall")[0].columns) == 6
    overall = leaderboard_rows(df, "overall")
    assert "ClfOnly" not in [r[1] for r in overall]

    for key in board_keys(df):
        rows = leaderboard_rows(df, key)
        assert len(rows[0]) == len(leaderboard_columns(df, key))
        names = [r[1] for r in rows]
        assert names[0] == "Best" and names[-1] == "Worst"
        # The baseline is in italics, at Elo 1000.
        assert rows[names.index("*SeasonalNaive*")][2] == 1000
        # Row i, column j: share of datasets where i beats j.
        wins = win_rates(*board_scores(df, key)[:2]).to_numpy()
        off_diagonal = ~np.eye(len(names), dtype=bool)
        assert np.allclose((wins + wins.T)[off_diagonal], 1)

    # Forecasting metrics are relative to the baseline, lower is better.
    assert leaderboard_columns(df, "forecasting")[7] == "rWQL ↓"
    rwql = {r[1]: r[7] for r in leaderboard_rows(df, "forecasting")}
    assert rwql["*SeasonalNaive*"] == 1 and rwql["Best"] < 1 < rwql["Worst"]


def test_failed_run_scores_worst():
    df = _results()
    failed = (df["solver_name"] == "Best") & (df["dataset_name"] == "C1")
    scores = board_scores(df[~failed], "classification")[0]
    # The failed dataset is kept, with the worst score for Best.
    assert scores.shape[1] == 3
    assert scores.loc["Best", "C1"] == -np.inf  # shown as "failed"
    # In its metrics, it counts as the worst score of C1, with a star.
    rows = {r[1]: r for r in leaderboard_rows(df[~failed], "classification")}
    full = {r[1]: r for r in leaderboard_rows(df, "classification")}
    assert rows["Best"][7].endswith("*")
    assert rows["Worst"][7] < float(rows["Best"][7][:-1]) < full["Best"][7]
    assert rows["Worst"][7] == full["Worst"][7]


def test_dataset_without_the_primary_metric():
    df = _results()
    # Like Enedis: forecasting datasets that report MAE but no WQL.
    other = df[df["objective_wql"].notna()].rename(columns={"objective_wql": "mae"})
    other = other.assign(
        dataset_name="E" + other["dataset_name"], objective_mae=other["mae"]
    )
    df = pd.concat([df, other.drop(columns="mae")], ignore_index=True)

    scores, metric_of, _ = board_scores(df, "forecasting")
    assert list(scores.columns) == ["EF1", "EF2", "EF3", "F1", "F2", "F3"]
    assert metric_of["F1"] == ("objective_wql", "WQL")
    assert metric_of["EF1"] == ("objective_mae", "MAE")
    # Each metric is aggregated over the datasets that report it.
    columns = leaderboard_columns(df, "forecasting")
    assert columns[7:9] == ["rWQL ↓", "rMAE ↓"]
    row = leaderboard_rows(df, "forecasting")[0]
    assert row[7] is not None and row[8] is not None
    # A run with only such datasets still has a forecasting board.
    only = df[df["objective_wql"].isna()]
    assert board_keys(only) == ["overall", "forecasting", "classification"]


def test_relative_metric_has_the_same_baseline_on_every_board():
    df = _results()
    # Like SeasonalNaive, a baseline that only runs the forecasting task is
    # not on the overall board.
    df = df[(df["solver_name"] != "SeasonalNaive") | df["objective_wql"].notna()]
    forecasting = {r[1]: r[7] for r in leaderboard_rows(df, "forecasting")}
    assert forecasting["*SeasonalNaive*"] == 1
    assert leaderboard_columns(df, "overall")[7] == "rWQL ↓"
    overall = {r[1]: r[7] for r in leaderboard_rows(df, "overall")}
    assert overall == {s: forecasting[s] for s in ("Best", "Worst")}
    # Without any baseline, the metric is the plain mean.
    df = df[df["solver_name"] != "SeasonalNaive"]
    assert leaderboard_columns(df, "forecasting")[7] == "WQL ↓"


def test_no_board():
    df = _results()
    df = df[df["solver_name"] == "Best"]
    assert board_keys(df) == []
    # A plot option cannot be empty: the plots show the empty overall board.
    assert board_options(df) == ["overall"]
    assert board_scores(df, "overall") is None
    assert leaderboard_rows(df, "overall") == []
