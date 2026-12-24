"""Threshold explorer logic for the Streamlit app, using only committed outputs (no refitting)."""

from __future__ import annotations

import pandas as pd


def pick_by_recall(curve: pd.DataFrame, target: float) -> pd.Series:
    """Validation-based choice: fewest validation false alerts among thresholds with validation recall >= target.

    Ties go to the higher threshold. If no threshold reaches the target, the one with the highest validation recall.
    """
    ok = curve[curve["val_recall"] >= target - 1e-12]
    if len(ok):
        return ok.sort_values(["val_false_alerts_per_engine", "threshold"], ascending=[True, False], kind="mergesort").iloc[0]
    return curve.sort_values(["val_recall", "val_false_alerts_per_engine", "threshold"], ascending=[False, True, False], kind="mergesort").iloc[0]


def pick_by_cost(curve: pd.DataFrame, ratio: float) -> pd.Series:
    cost = ratio * (1 - curve["val_recall"]) + curve["val_false_alerts_per_engine"]
    return curve.assign(cost=cost).sort_values(["cost", "threshold"], ascending=[True, False], kind="mergesort").iloc[0]


def compare(curves: pd.DataFrame, policy: str, value: float, ratio: float = 20.0) -> pd.DataFrame:
    """One row per method: the validation-chosen threshold and what it gives on validation and on test engines."""
    rows = []
    for m, c in curves.groupby("method", sort=False):
        r = pick_by_recall(c, value) if policy == "recall" else pick_by_cost(c, value)
        rows.append({
            "method": m, "threshold": r["threshold"],
            "val_recall": r["val_recall"], "val_false_alerts_per_100": 100 * r["val_false_alerts_per_engine"],
            "test_recall": r["recall"], "test_false_alerts_per_100": 100 * r["false_alerts_per_engine"],
            "test_cost": ratio * (1 - r["recall"]) + r["false_alerts_per_engine"] if policy == "recall" else value * (1 - r["recall"]) + r["false_alerts_per_engine"],
        })
    return pd.DataFrame(rows)
