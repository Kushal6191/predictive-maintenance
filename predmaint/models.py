"""Alert scorers: hand-written rules and learned models, all behind one interface.

A `Scorer` maps a feature `Table` to one score per row. Higher means closer to failure. Learned models
are fitted on training rows; their raw probabilities are then calibrated on validation rows (Platt scaling).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .features import Table

RULE_METHODS = ("age_rule", "sensor_rule", "smoothed_sensor_rule", "composite_rule")
LEARNED_METHODS = ("logreg_current", "logreg_rolling", "gbm_current", "gbm_rolling")
ALL_METHODS = RULE_METHODS + LEARNED_METHODS
LABELS = {
    "age_rule": "Age rule",
    "sensor_rule": "Best single sensor",
    "smoothed_sensor_rule": "Smoothed best sensor",
    "composite_rule": "Composite health index",
    "logreg_current": "Logistic regression, current cycle",
    "logreg_rolling": "Logistic regression, rolling features",
    "gbm_current": "Gradient boosting, current cycle",
    "gbm_rolling": "Gradient boosting, rolling features",
}


@dataclass
class Scorer:
    """`score` is what alerts threshold: a raw rule value, or the calibrated log-odds of failing within the horizon."""

    name: str
    score: Callable[[Table], np.ndarray]
    info: dict = field(default_factory=dict)
    raw: Callable[[Table], np.ndarray] | None = None  # uncalibrated log-odds, learned models only
    proba: Callable[[Table], np.ndarray] | None = None  # calibrated probability, learned models only


def _oriented_auc(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(AUC after flipping the sign if needed, sign)."""
    auc = roc_auc_score(y, x)
    return (auc, 1.0) if auc >= 0.5 else (1.0 - auc, -1.0)


def fit_rule(name: str, train: Table) -> Scorer:
    """Rules use training rows only to pick which sensors to read and which way is 'worse'."""
    y = train.y
    if name == "age_rule":
        return Scorer(name, lambda t: t.cycle.astype(float))
    if name == "sensor_rule":
        picks = [(j, *_oriented_auc(train.Z[:, j], y)) for j in range(train.Z.shape[1])]
        j, auc, sign = max(picks, key=lambda p: (p[1], -p[0]))
        return Scorer(name, lambda t: sign * t.Z[:, j], {"sensor": train.sensors[j], "sign": sign, "train_auc": auc})
    ranked = sorted(
        ((j, *_oriented_auc(train.rule_mean[:, j], y)) for j in range(train.Z.shape[1])), key=lambda p: (-p[1], p[0])
    )
    if name == "smoothed_sensor_rule":
        j, auc, sign = ranked[0]
        return Scorer(
            name, lambda t: sign * t.rule_mean[:, j], {"sensor": train.sensors[j], "sign": sign, "train_auc": auc}
        )
    if name == "composite_rule":
        top = ranked[:4]
        js = [p[0] for p in top]
        signs = np.array([p[2] for p in top])
        return Scorer(
            name,
            lambda t: (t.rule_mean[:, js] * signs).mean(axis=1),
            {"sensors": [train.sensors[j] for j in js], "signs": signs.tolist()},
        )
    raise ValueError(f"unknown rule {name!r}")


def _make_estimator(kind: str, cfg: Config):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    if kind == "gbm":
        return HistGradientBoostingClassifier(
            max_iter=cfg.gbm_iter,
            learning_rate=cfg.gbm_lr,
            max_leaf_nodes=cfg.gbm_leaves,
            min_samples_leaf=cfg.gbm_min_leaf,
            l2_regularization=cfg.gbm_l2,
            early_stopping=False,
            random_state=cfg.model_seed,
        )
    raise ValueError(kind)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # stable for large |z|


def fit_learned(kind: str, train: Table, cfg: Config, groups: tuple[str, ...], age: bool, name: str) -> Scorer:
    """Fit one probability model on training rows using the selected feature groups."""
    cols = train.columns(groups, age)
    est = _make_estimator(kind, cfg).fit(train.X[:, cols], train.y)

    def raw(t: Table) -> np.ndarray:
        return est.decision_function(t.X[:, cols])  # log-odds; avoids probabilities saturating at 1.0

    return Scorer(name, raw, {"n_features": int(len(cols))}, raw=raw)


def calibrate(scorer: Scorer, val: Table) -> Scorer:
    """Platt scaling of the log-odds, fitted on validation rows. Monotone, so it never reorders scores."""
    assert scorer.raw is not None
    raw = scorer.raw
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(raw(val)[:, None], val.y)
    a, b = float(cal.coef_[0, 0]), float(cal.intercept_[0])

    def score(t: Table) -> np.ndarray:
        return a * raw(t) + b

    def proba(t: Table) -> np.ndarray:
        return sigmoid(score(t))

    return Scorer(scorer.name, score, {**scorer.info, "platt_coef": a, "platt_intercept": b}, raw=raw, proba=proba)


ROLLING_GROUPS = ("cur", "m5", "m15", "sd15", "slope15", "d0")
FEATURE_SETS = {"current": (("cur",), True), "rolling": (ROLLING_GROUPS, True)}


def fit_method(name: str, train: Table, val: Table, cfg: Config) -> Scorer:
    if name in RULE_METHODS:
        return fit_rule(name, train)
    kind, fs = name.split("_")
    groups, age = FEATURE_SETS[fs]
    return calibrate(fit_learned(kind, train, cfg, groups, age, name), val)
