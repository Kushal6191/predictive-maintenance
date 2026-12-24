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

RULE_METHODS = ("age_rule", "sensor_rule", "smoothed_sensor_rule", "composite_rule")  # the four declared rule baselines
EXTRA_METHODS = ("tuned_rule", "gbm_rolling_actionable")  # supplementary, added after the test run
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
    "tuned_rule": "Tuned rule (inner cross-validation)",
    "gbm_rolling_actionable": "Gradient boosting, rolling, actionable-window label",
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


def fit_learned(
    kind: str, train: Table, cfg: Config, groups: tuple[str, ...], age: bool, name: str, actionable: bool = False
) -> Scorer:
    """Fit one probability model on training rows using the selected feature groups.

    `actionable=True` trains only on rows with RUL >= min_lead, so the label means "RUL in [min_lead, horizon]
    versus beyond the horizon" and rows too close to failure to act on are not taught as positives.
    """
    cols = train.columns(groups, age)
    rows = (train.rul >= cfg.min_lead) if actionable else np.ones(len(train.y), dtype=bool)
    est = _make_estimator(kind, cfg).fit(train.X[rows][:, cols], train.y[rows])

    def raw(t: Table) -> np.ndarray:
        return est.decision_function(t.X[:, cols])  # log-odds; avoids probabilities saturating at 1.0

    return Scorer(name, raw, {"n_features": int(len(cols))}, raw=raw)


def calibrate(scorer: Scorer, val: Table, rows: np.ndarray | None = None) -> Scorer:
    """Platt scaling of the log-odds, fitted on validation rows (optionally a subset). Monotone if the slope is > 0.

    The fitted slope is stored in `info["platt_coef"]`; `info["platt_monotone"]` is False if it came out <= 0, in which
    case the calibrated score would reorder (or flip) the raw ranking. The pipeline reports the smallest slope.
    """
    assert scorer.raw is not None
    raw = scorer.raw
    rows = np.ones(len(val.y), dtype=bool) if rows is None else rows
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(raw(val)[rows][:, None], val.y[rows])
    a, b = float(cal.coef_[0, 0]), float(cal.intercept_[0])

    def score(t: Table) -> np.ndarray:
        return a * raw(t) + b

    def proba(t: Table) -> np.ndarray:
        return sigmoid(score(t))

    return Scorer(scorer.name, score, {**scorer.info, "platt_coef": a, "platt_intercept": b, "platt_monotone": bool(a > 0)}, raw=raw, proba=proba)


ROLLING_GROUPS = ("cur", "m5", "m15", "sd15", "slope15", "d0")
FEATURE_SETS = {"current": (("cur",), True), "rolling": (ROLLING_GROUPS, True)}


# ---------------------------------------------------------------- stronger rule baseline (supplementary)
TUNE_SIZES, TUNE_WINDOWS, TUNE_PERSIST, TUNE_FOLDS = (1, 2, 4, 6, 8), (1, 5, 10, 15, 25), (1, 3, 5), 5


def _per_engine(x: np.ndarray, bounds: np.ndarray, fn) -> np.ndarray:
    out = np.empty_like(x)
    for s, e in bounds:
        out[s:e] = fn(x[s:e])
    return out


def _persist(score: np.ndarray, bounds: np.ndarray, p: int) -> np.ndarray:
    """Trailing minimum over p cycles: the rule fires only after p consecutive cycles at or above the threshold."""
    if p == 1:
        return score

    def f(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        for i in range(1, p):
            out[i:] = np.minimum(out[i:], x[:-i])
        out[: p - 1] = x.min() - 1e6  # fewer than p cycles seen: cannot fire
        return out

    return _per_engine(score, bounds, f)


def _smoothed(Z: np.ndarray, bounds: np.ndarray, w: int) -> np.ndarray:
    from .features import trailing_mean

    out = np.empty_like(Z)
    for s, e in bounds:
        out[s:e] = Z[s:e] if w == 1 else trailing_mean(Z[s:e], w)
    return out


def _rank(Zs: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sensor order (best first) by oriented AUC, and the sign that makes higher mean worse."""
    res = [_oriented_auc(Zs[:, j], y) for j in range(Zs.shape[1])]
    order = np.array(sorted(range(len(res)), key=lambda j: (-res[j][0], j)))
    return order, np.array([r[1] for r in res])


def fit_tuned_rule(train: Table, cfg: Config) -> Scorer:
    """Hand-style rule whose sensor count, smoothing window and persistence are picked by engine-grouped cross-validation.

    Grid fixed in advance (TUNE_*). For each window, sensors are ranked on the training folds only and the held-out fold
    is scored, so the pooled out-of-fold scores never use a held-out engine's labels. The configuration with the fewest
    pooled out-of-fold false alerts at the recall target wins (ties: fewer sensors, shorter window, less persistence).
    """
    from .alerts import choose_recall_target, compute_outcomes, threshold_grid

    fold = np.empty(len(train.y), dtype=int)
    for k, (s, e) in enumerate(train.bounds):
        fold[s:e] = k % TUNE_FOLDS
    oof: dict[tuple[int, int], np.ndarray] = {}
    for w in TUNE_WINDOWS:
        Zs = _smoothed(train.Z, train.bounds, w)
        scores = {k: np.zeros(len(train.y)) for k in TUNE_SIZES}
        for f in range(TUNE_FOLDS):
            tr, ho = fold != f, fold == f
            order, sign = _rank(Zs[tr], train.y[tr])
            for k in TUNE_SIZES:
                top = order[:k]
                scores[k][ho] = (Zs[ho][:, top] * sign[top]).mean(axis=1)
        for k in TUNE_SIZES:
            oof[(k, w)] = scores[k]
    best, best_key = None, None
    table = []
    for (k, w), sc in oof.items():
        for p in TUNE_PERSIST:
            ps = _persist(sc, train.bounds, p)
            grid = threshold_grid(ps, 100)
            out = compute_outcomes(ps, train.rul, train.bounds, grid, cfg)
            ch = choose_recall_target(out, cfg.recall_target)
            key = (not ch.target_met, float(out.fa_per_engine()[ch.index]), k, w, p)
            table.append({"sensors": k, "window": w, "persistence": p, "oof_recall": float(out.recall()[ch.index]), "oof_fa_per_engine": key[1]})
            if best_key is None or key < best_key:
                best, best_key = (k, w, p), key
    k, w, p = best
    order, sign = _rank(_smoothed(train.Z, train.bounds, w), train.y)
    top = order[:k]

    def score(t: Table) -> np.ndarray:
        return _persist((_smoothed(t.Z, t.bounds, w)[:, top] * sign[top]).mean(axis=1), t.bounds, p)

    info = {"sensors": [train.sensors[j] for j in top], "window": w, "persistence": p, "grid_size": len(oof) * len(TUNE_PERSIST), "inner_oof_fa_per_engine": best_key[1]}
    return Scorer("tuned_rule", score, info)


def fit_method(name: str, train: Table, val: Table, cfg: Config) -> Scorer:
    if name == "tuned_rule":
        return fit_tuned_rule(train, cfg)
    if name == "gbm_rolling_actionable":
        sc = fit_learned("gbm", train, cfg, ROLLING_GROUPS, True, name, actionable=True)
        return calibrate(sc, val, rows=val.rul >= cfg.min_lead)
    if name in RULE_METHODS:
        return fit_rule(name, train)
    kind, fs = name.split("_")
    groups, age = FEATURE_SETS[fs]
    return calibrate(fit_learned(kind, train, cfg, groups, age, name), val)
