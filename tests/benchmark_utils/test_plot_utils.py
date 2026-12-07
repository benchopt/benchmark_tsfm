"""Check the leaderboard tables on a small synthetic table."""

import numpy as np
import pandas as pd

from benchmark_utils.plot_utils import (
    board_keys,
    board_scores,
    leaderboard_columns,
    leaderboard_rows,
    win_rates,
)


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
