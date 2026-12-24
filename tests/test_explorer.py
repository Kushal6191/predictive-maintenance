from pathlib import Path

import pandas as pd

from predmaint.explorer import compare, pick_by_cost, pick_by_recall

EV = Path(__file__).resolve().parent.parent / "evaluation"


def _curve():
    return pd.DataFrame({
        "method": "m", "threshold": [1.0, 2.0, 3.0, 4.0],
        "val_recall": [1.0, 0.9, 0.9, 0.5], "val_false_alerts_per_engine": [3.0, 0.5, 0.5, 0.0],
        "recall": [1.0, 0.8, 0.85, 0.5], "false_alerts_per_engine": [3.0, 0.4, 0.6, 0.0],
    })


def test_recall_pick_takes_fewest_false_alerts_then_higher_threshold():
    assert pick_by_recall(_curve(), 0.9)["threshold"] == 3.0
    assert pick_by_recall(_curve(), 1.0)["threshold"] == 1.0


def test_unreachable_recall_falls_back_to_best_recall():
    assert pick_by_recall(_curve(), 1.5)["threshold"] == 1.0


def test_cost_pick_moves_with_ratio():
    assert pick_by_cost(_curve(), 1.0)["threshold"] == 4.0
    assert pick_by_cost(_curve(), 100.0)["threshold"] == 1.0


def test_compare_reports_test_columns_for_the_validation_choice():
    t = compare(_curve(), "recall", 0.9).iloc[0]
    assert t["threshold"] == 3.0 and t["test_recall"] == 0.85 and t["test_false_alerts_per_100"] == 60.0


def test_explorer_reproduces_the_committed_operating_points():
    curves = pd.read_csv(EV / "threshold_curves.csv")
    ops = pd.read_csv(EV / "operating_points.csv")
    rt = ops[ops["policy"] == "recall_target"].set_index("method")
    got = compare(curves, "recall", 0.90).set_index("method")
    for m in rt.index:
        assert abs(got.loc[m, "threshold"] - rt.loc[m, "threshold"]) < 1e-3, m
        assert abs(got.loc[m, "test_recall"] - rt.loc[m, "test_recall"]) < 1e-3
    c20 = ops[ops["policy"] == "cost@20"].set_index("method")
    got = compare(curves, "cost", 20.0, ratio=20.0).set_index("method")
    for m in c20.index:
        assert abs(got.loc[m, "test_recall"] - c20.loc[m, "test_recall"]) < 1e-3, m
