"""Causal features: the value at cycle t uses only cycles up to and including t.

`Normalizer` is fitted on training engines only. `build_features` then maps any fleet slice to a
`Table` holding the feature matrix, labels and engine boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import SENSORS

W_SHORT, W_LONG, W_START = 5, 15, 10  # trailing windows; cycles averaged for the engine's own start
RULE_WINDOW = 10  # smoothing window used by the smoothed sensor rules
GROUPS = ("cur", "m5", "m15", "sd15", "slope15", "d0")  # per-sensor feature groups


@dataclass
class Normalizer:
    """Per-operating-condition mean and standard deviation of every sensor, from training rows."""

    by_condition: bool = True
    min_std: float = 1e-6
    mean_: dict = field(default_factory=dict)
    std_: dict = field(default_factory=dict)
    sensors_: list[str] = field(default_factory=list)

    def fit(self, train: pd.DataFrame) -> "Normalizer":
        key = train["condition"] if self.by_condition else pd.Series("all", index=train.index)
        g = train.groupby(key.to_numpy())
        self.mean_ = {k: v.to_numpy() for k, v in g[SENSORS].mean().iterrows()}
        self.std_ = {k: v.to_numpy() for k, v in g[SENSORS].std(ddof=0).iterrows()}
        # Keep sensors that vary inside operating conditions (pooled within-condition variance).
        within = np.mean([self.std_[k] ** 2 for k in self.std_], axis=0) ** 0.5
        self.sensors_ = [s for s, w in zip(SENSORS, within) if w > self.min_std]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.mean_:
            raise RuntimeError("Normalizer is not fitted")
        keys = df["condition"].to_numpy() if self.by_condition else np.full(len(df), "all")
        idx = [SENSORS.index(s) for s in self.sensors_]
        X = df[self.sensors_].to_numpy(dtype=np.float64)
        out = np.empty_like(X)
        for k in np.unique(keys):
            m = keys == k
            if k not in self.mean_:
                raise KeyError(f"operating condition {k!r} not seen in training data")
            out[m] = (X[m] - self.mean_[k][idx]) / np.maximum(self.std_[k][idx], self.min_std)
        return out


def _trailing_sum(a: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(a, axis=0)
    out = c.copy()
    if len(a) > w:
        out[w:] -= c[:-w]
    return out


def trailing_mean(z: np.ndarray, w: int) -> np.ndarray:
    n = np.minimum(np.arange(1, len(z) + 1), w)[:, None]
    return _trailing_sum(z, w) / n


def trailing_std(z: np.ndarray, w: int) -> np.ndarray:
    n = np.minimum(np.arange(1, len(z) + 1), w)[:, None]
    mean = _trailing_sum(z, w) / n
    var = _trailing_sum(z * z, w) / n - mean * mean
    return np.sqrt(np.maximum(var, 0.0))


def trailing_slope(z: np.ndarray, w: int) -> np.ndarray:
    """OLS slope per cycle over the last (up to) w points; 0 until three points exist."""
    T = len(z)
    i = np.arange(T, dtype=np.float64)[:, None]
    n = np.minimum(np.arange(1, T + 1), w).astype(np.float64)[:, None]
    sx, si, sii = _trailing_sum(z, w), _trailing_sum(i, w), _trailing_sum(i * i, w)
    six = _trailing_sum(i * z, w)
    den = n * sii - si * si
    num = n * six - si * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where((n >= 3) & (den > 0), num / den, 0.0)
    return slope


def start_level(z: np.ndarray, k: int) -> np.ndarray:
    """Mean of the engine's first min(t+1, k) cycles. Uses no cycle after t."""
    n = np.minimum(np.arange(1, len(z) + 1), k)[:, None]
    c = np.cumsum(z, axis=0)
    first = np.where(np.arange(len(z))[:, None] < k, c, c[k - 1 : k] if len(z) >= k else c[-1:])
    return first / n


def engine_features(z: np.ndarray) -> dict[str, np.ndarray]:
    """All per-sensor feature groups for one engine's (T, K) normalised sensor matrix."""
    m5 = trailing_mean(z, W_SHORT)
    return {
        "cur": z,
        "m5": m5,
        "m15": trailing_mean(z, W_LONG),
        "sd15": trailing_std(z, W_LONG),
        "slope15": trailing_slope(z, W_LONG),
        "d0": m5 - start_level(z, W_START),
    }


@dataclass
class Table:
    """Feature matrix plus everything needed to score alerts, aligned row for row."""

    X: np.ndarray
    names: list[str]
    engine: np.ndarray
    subset: np.ndarray
    cycle: np.ndarray
    rul: np.ndarray
    y: np.ndarray  # 1 when rul <= horizon
    Z: np.ndarray  # normalised sensors (cur)
    rule_mean: np.ndarray  # trailing RULE_WINDOW mean of Z, used by the smoothed rules
    sensors: list[str]
    bounds: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=int))  # (start, end) per engine

    def __len__(self) -> int:
        return len(self.y)

    @property
    def engines(self) -> np.ndarray:
        return self.engine[self.bounds[:, 0]]

    def columns(self, groups: tuple[str, ...], age: bool) -> np.ndarray:
        keep = [j for j, n in enumerate(self.names) if (n == "age" and age) or n.split("__")[-1] in groups]
        return np.array(keep, dtype=int)


def build_features(df: pd.DataFrame, norm: Normalizer, horizon: int) -> Table:
    """Feature table for the rows of `df` (sorted by engine, cycle), using a fitted normaliser."""
    Z = norm.transform(df)
    engine = df["engine"].to_numpy()
    starts = np.flatnonzero(np.r_[True, engine[1:] != engine[:-1]])
    ends = np.r_[starts[1:], len(df)]
    K = Z.shape[1]
    feats = {g: np.empty_like(Z) for g in GROUPS}
    rule_mean = np.empty_like(Z)
    for s, e in zip(starts, ends):
        f = engine_features(Z[s:e])
        for g in GROUPS:
            feats[g][s:e] = f[g]
        rule_mean[s:e] = trailing_mean(Z[s:e], RULE_WINDOW)
    names = [f"{sen}__{g}" for g in GROUPS for sen in norm.sensors_]
    X = np.hstack([feats[g] for g in GROUPS] + [df["cycle"].to_numpy(dtype=np.float64)[:, None]])
    names.append("age")
    rul = df["rul"].to_numpy()
    return Table(
        X=X,
        names=names,
        engine=engine,
        subset=df["subset"].to_numpy(),
        cycle=df["cycle"].to_numpy(),
        rul=rul,
        y=(rul <= horizon).astype(int),
        Z=Z,
        rule_mean=rule_mean,
        sensors=list(norm.sensors_),
        bounds=np.column_stack([starts, ends]),
    )
