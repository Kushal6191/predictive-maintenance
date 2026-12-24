"""Every setting that defines the experiment.

Declared in docs/PREDECLARATION.md before any model was fitted: horizon, min_lead, lockout, recall_target, cost_ratio,
split seed and fractions, the success-criteria thresholds, n_boot and n_resplits.
Fixed separately in this file before the first model was fitted, but NOT written in that document (so git history
cannot confirm their timing): the boosting settings, grid_points, boot_seed and model_seed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")


@dataclass(frozen=True)
class Config:
    # Alert definition
    horizon: int = 50  # H: an alert with RUL <= horizon is a true alert
    min_lead: int = 10  # L_min: a true alert needs at least this many cycles of warning
    lockout: int = 20  # after a false alert the next alert can fire this many cycles later (alerts in between are suppressed)
    # Operating points
    recall_target: float = 0.90
    cost_ratio: float = 20.0  # cost of a missed failure in units of one false alert
    cost_ratios: tuple[float, ...] = (5.0, 10.0, 20.0, 50.0, 100.0)
    # Split
    split_seed: int = 2026
    frac_train: float = 0.6
    frac_val: float = 0.2
    # Success criteria
    target_reduction: float = 0.20
    recall_tolerance: float = 0.05
    ece_target: float = 0.05
    # Uncertainty
    n_boot: int = 2000
    boot_seed: int = 7
    n_resplits: int = 20
    # Model settings (fixed in this file before the first fit; not in PREDECLARATION.md)
    model_seed: int = 0
    gbm_iter: int = 200
    gbm_lr: float = 0.06
    gbm_leaves: int = 15
    gbm_min_leaf: int = 200
    gbm_l2: float = 1.0
    # Threshold grid: quantiles of validation scores, dense in the upper tail
    grid_points: int = 300

    def __post_init__(self) -> None:
        if self.lockout < 1 or self.min_lead < 0 or self.min_lead > self.horizon:
            raise ValueError("need lockout >= 1 and 0 <= min_lead <= horizon")

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


DEFAULT = Config()
