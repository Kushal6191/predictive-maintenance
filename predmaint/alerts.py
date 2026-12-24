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
    if lockout < 1 or min_lead < 0 or min_lead > horizon:
        raise ValueError("need lockout >= 1 and 0 <= min_lead <= horizon")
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

    def total_cost(self, ratio: float) -> np.ndarray:
        """Total cost over all engines for each threshold: ratio per missed failure plus 1 per false alert.

        Built from integer counts, so equal totals compare exactly equal (no floating-point tie errors).
        """
        return ratio * (~self.caught).sum(axis=0) + self.false_alerts.sum(axis=0)

    def cost(self, ratio: float) -> np.ndarray:
        """Mean cost per engine for each threshold."""
        return self.total_cost(ratio) / self.caught.shape[0]

    def at(self, g: int) -> "Outcomes":
        return Outcomes(
            self.thresholds[g : g + 1], self.caught[:, g : g + 1], self.false_alerts[:, g : g + 1], self.warning[:, g : g + 1]
        )


def threshold_grid(scores: np.ndarray, points: int) -> np.ndarray:
    """Candidate thresholds: quantiles of the given (validation) scores, dense in the upper tail."""
    q = 1.0 - np.geomspace(1e-3, 1.0, points)
    return np.unique(np.quantile(scores, np.clip(q, 0.0, 1.0)))


def exact_grid(scores: np.ndarray) -> np.ndarray:
    """Every distinct outcome class: each distinct score value as a threshold, plus one above the maximum (never alert)."""
    u = np.unique(scores)
    return np.append(u, np.nextafter(u[-1], np.inf))


def compute_outcomes(
    score: np.ndarray, rul: np.ndarray, bounds: np.ndarray, thresholds: np.ndarray, cfg: Config
) -> Outcomes:
    """Per-engine outcomes at every threshold.

    An engine's alert set at threshold t is {cycles with score >= t}, which only changes when t crosses one of that
    engine's own score values. So each engine is simulated once per distinct own score and the result is looked up for
    every requested threshold. This is exact (a test compares it with simulating every threshold directly).
    """
    thresholds = np.asarray(thresholds, dtype=float)
    E, G = len(bounds), len(thresholds)
    caught = np.zeros((E, G), dtype=bool)
    fa = np.zeros((E, G), dtype=np.int64)
    warn = np.full((E, G), np.nan)
    if E * G <= len(score):  # few thresholds: simulating each one directly is cheaper (and trivially exact)
        for e, (s, t) in enumerate(bounds):
            for g, thr in enumerate(thresholds):
                caught[e, g], fa[e, g], warn[e, g] = simulate_engine(score[s:t], rul[s:t], thr, cfg.horizon, cfg.min_lead, cfg.lockout)
        return Outcomes(thresholds, caught, fa, warn)
    for e, (s, t) in enumerate(bounds):
        sc, ru = score[s:t], rul[s:t]
        u = np.unique(sc)
        res = [simulate_engine(sc, ru, x, cfg.horizon, cfg.min_lead, cfg.lockout) for x in u]
        c_u = np.array([r[0] for r in res], dtype=bool)
        f_u = np.array([r[1] for r in res], dtype=np.int64)
        w_u = np.array([r[2] for r in res], dtype=float)
        k = np.searchsorted(u, thresholds, side="left")  # smallest own score >= threshold
        ok = k < len(u)
        caught[e, ok], fa[e, ok], warn[e, ok] = c_u[k[ok]], f_u[k[ok]], w_u[k[ok]]
    return Outcomes(thresholds, caught, fa, warn)


@dataclass(frozen=True)
class Choice:
    index: int
    threshold: float
    target_met: bool


def choose_recall_target(out: Outcomes, target: float, tie: str = "high") -> Choice:
    """Threshold with the fewest false alerts among those reaching `target` recall.

    Ties in false alerts (the tie-break was NOT in docs/PREDECLARATION.md; it was chosen while writing the code):
      * `tie="high"`   the highest threshold. Used for the primary result, as run.
      * `tie="low"`    the lowest threshold, which keeps the most recall. Exploratory, added after the test run.
      * `tie="recall"` most validation recall, then the highest threshold. Declared for future work only.
    If no threshold reaches the target, take the one with the highest recall (ties: fewest false alerts, then higher
    threshold) and report target_met False. Recall is not monotone in the threshold because of the lockout: a lower
    threshold can raise an early false alert whose lockout hides the alert that would have been a catch.
    """
    if tie not in ("high", "low", "recall"):
        raise ValueError(tie)
    rec, fa = out.recall(), out.fa_per_engine()
    ok = np.flatnonzero(rec >= target - 1e-12)
    if len(ok):
        if tie == "recall":
            order = np.lexsort((-out.thresholds[ok], -rec[ok], fa[ok]))
        else:
            sign = -1.0 if tie == "high" else 1.0
            order = np.lexsort((sign * out.thresholds[ok], fa[ok]))
        best = ok[order[0]]
        return Choice(int(best), float(out.thresholds[best]), True)
    order = np.lexsort((-out.thresholds, fa, -rec))
    return Choice(int(order[0]), float(out.thresholds[order[0]]), False)


def choose_min_cost(out: Outcomes, ratio: float) -> Choice:
    """Threshold with the lowest mean cost (ties: higher threshold, i.e. fewer alerts)."""
    cost = out.total_cost(ratio)  # integer-count totals: exact ties
    best = np.lexsort((-out.thresholds, cost))[0]
    return Choice(int(best), float(out.thresholds[best]), True)
