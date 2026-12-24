"""Turn per-cycle scores into per-engine alert outcomes, and choose thresholds.

Outcome of one engine at one threshold (see docs/PREDECLARATION.md):
  * first alert with RUL in [min_lead, horizon]  -> caught, warning cycles = RUL at that alert
  * alert with RUL > horizon                     -> false alert; the next alert can fire `lockout` cycles later
  * alert with RUL < min_lead, or no alert       -> missed
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config


def simulate_engine(
    score: np.ndarray, rul: np.ndarray, threshold: float, horizon: int, min_lead: int, lockout: int
) -> tuple[bool, int, float]:
    """(caught, number of false alerts, warning cycles or nan) for one engine's score trace."""
    idx = np.flatnonzero(score >= threshold)
    n_false = 0
    i = 0  # first cycle at which an alert may fire
    while True:
        k = np.searchsorted(idx, i)
        if k == len(idx):
            return False, n_false, np.nan
        t = idx[k]
        r = rul[t]
        if r <= horizon:
            if r >= min_lead:
                return True, n_false, float(r)
            return False, n_false, np.nan  # too late to act
        n_false += 1
        i = t + lockout


@dataclass
class Outcomes:
    """Per-engine results over a threshold grid. Rows are engines, columns are thresholds."""

    thresholds: np.ndarray
    caught: np.ndarray  # (E, G) bool
    false_alerts: np.ndarray  # (E, G) int
    warning: np.ndarray  # (E, G) float, nan when not caught

    def recall(self) -> np.ndarray:
        return self.caught.mean(axis=0)

    def fa_per_engine(self) -> np.ndarray:
        return self.false_alerts.mean(axis=0)

    def cost(self, ratio: float) -> np.ndarray:
        """Mean cost per engine for each threshold: ratio per missed failure plus 1 per false alert."""
        return ratio * (~self.caught).mean(axis=0) + self.false_alerts.mean(axis=0)

    def at(self, g: int) -> "Outcomes":
        return Outcomes(
            self.thresholds[g : g + 1], self.caught[:, g : g + 1], self.false_alerts[:, g : g + 1], self.warning[:, g : g + 1]
        )


def threshold_grid(scores: np.ndarray, points: int) -> np.ndarray:
    """Candidate thresholds: quantiles of the given (validation) scores, dense in the upper tail."""
    q = 1.0 - np.geomspace(1e-3, 1.0, points)
    return np.unique(np.quantile(scores, np.clip(q, 0.0, 1.0)))


def compute_outcomes(
    score: np.ndarray, rul: np.ndarray, bounds: np.ndarray, thresholds: np.ndarray, cfg: Config
) -> Outcomes:
    E, G = len(bounds), len(thresholds)
    caught = np.zeros((E, G), dtype=bool)
    fa = np.zeros((E, G), dtype=np.int64)
    warn = np.full((E, G), np.nan)
    for e, (s, t) in enumerate(bounds):
        sc, ru = score[s:t], rul[s:t]
        for g, thr in enumerate(thresholds):
            c, n, w = simulate_engine(sc, ru, thr, cfg.horizon, cfg.min_lead, cfg.lockout)
            caught[e, g], fa[e, g], warn[e, g] = c, n, w
    return Outcomes(np.asarray(thresholds, dtype=float), caught, fa, warn)


@dataclass(frozen=True)
class Choice:
    index: int
    threshold: float
    target_met: bool


def choose_recall_target(out: Outcomes, target: float, tie: str = "high") -> Choice:
    """Threshold with the fewest false alerts among those reaching `target` recall.

    Ties in false alerts go to the higher threshold (`tie="high"`, the pre-declared and primary rule) or to the
    lower threshold, which keeps the most recall (`tie="low"`, an exploratory variant added after the test run).

    If no threshold reaches the target, take the one with the highest recall (ties: fewest false alerts)
    and report target_met False.
    """
    rec, fa = out.recall(), out.fa_per_engine()
    ok = np.flatnonzero(rec >= target - 1e-12)
    if len(ok):
        sign = -1.0 if tie == "high" else 1.0
        best = ok[np.lexsort((sign * out.thresholds[ok], fa[ok]))[0]]
        return Choice(int(best), float(out.thresholds[best]), True)
    order = np.lexsort((-out.thresholds, fa, -rec))
    return Choice(int(order[0]), float(out.thresholds[order[0]]), False)


def choose_min_cost(out: Outcomes, ratio: float) -> Choice:
    """Threshold with the lowest mean cost (ties: higher threshold, i.e. fewer alerts)."""
    cost = out.cost(ratio)
    best = np.lexsort((-out.thresholds, cost))[0]
    return Choice(int(best), float(out.thresholds[best]), True)
