"""One end-to-end experiment: split, features, fit every method, choose thresholds on validation.

`prepare` builds feature tables. The test table is built and scored only when asked for (`with_test`),
so development code that never asks for it cannot see test engines.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .alerts import (
    Choice,
    Outcomes,
    choose_min_cost,
    choose_recall_target,
    compute_outcomes,
    exact_grid,
    threshold_grid,
)
from .config import Config
from .features import GROUPS, Normalizer, Table, build_features
from .models import ALL_METHODS, FEATURE_SETS, RULE_METHODS, Scorer, calibrate, fit_learned, fit_method
from .splits import split_engines


@dataclass
class Prepared:
    cfg: Config
    split: dict[str, str]
    norm: Normalizer
    tables: dict[str, Table]  # 'train', 'val' and, only if requested, 'test'


def prepare(
    cfg: Config,
    fleet: pd.DataFrame,
    with_test: bool,
    by_condition: bool = True,
    split_seed: int | None = None,
) -> Prepared:
    seed = cfg.split_seed if split_seed is None else split_seed
    split = split_engines(fleet, seed, cfg.frac_train, cfg.frac_val)
    part = fleet["engine"].map(split)
    if part.isna().any():
        raise ValueError("split does not cover every engine in the fleet")
    train = fleet[part == "train"]
    norm = Normalizer(by_condition=by_condition).fit(train)  # training engines only
    tables = {"train": build_features(train, norm, cfg.horizon), "val": build_features(fleet[part == "val"], norm, cfg.horizon)}
    if with_test:
        tables["test"] = build_features(fleet[part == "test"], norm, cfg.horizon)
    return Prepared(cfg, split, norm, tables)


@dataclass
class MethodRun:
    name: str
    scorer: Scorer
    grid: np.ndarray
    val: Outcomes
    test: Outcomes | None
    recall_choice: Choice
    cost_choices: dict[float, Choice]
    score_val: np.ndarray
    score_test: np.ndarray | None = field(default=None, repr=False)


def run_scorer(scorer: Scorer, prep: Prepared, cfg: Config | None = None, exact: bool = False) -> MethodRun:
    """Choose every threshold from validation outcomes, then (if the test table exists) score test once."""
    cfg = cfg or prep.cfg
    val = prep.tables["val"]
    sv = scorer.score(val)
    grid = exact_grid(sv) if exact else threshold_grid(sv, cfg.grid_points)
    out_val = compute_outcomes(sv, val.rul, val.bounds, grid, cfg)
    rc = choose_recall_target(out_val, cfg.recall_target)
    cc = {r: choose_min_cost(out_val, r) for r in cfg.cost_ratios}
    out_test, st = None, None
    if "test" in prep.tables:
        test = prep.tables["test"]
        st = scorer.score(test)
        out_test = compute_outcomes(st, test.rul, test.bounds, grid, cfg)
    return MethodRun(scorer.name, scorer, grid, out_val, out_test, rc, cc, sv, st)


def run_methods(prep: Prepared, names: tuple[str, ...] = ALL_METHODS) -> dict[str, MethodRun]:
    tr, va = prep.tables["train"], prep.tables["val"]
    return {n: run_scorer(fit_method(n, tr, va, prep.cfg), prep) for n in names}


def pick_comparator(runs: dict[str, MethodRun]) -> str:
    """Rule baseline with the fewest validation false alerts at the recall target (ties: name order).

    Rules that miss the recall target on validation are ranked after those that reach it.
    """
    def key(n: str):
        r = runs[n]
        return (not r.recall_choice.target_met, r.val.fa_per_engine()[r.recall_choice.index], n)

    return min((n for n in RULE_METHODS if n in runs), key=key)


# Feature-set variants for the ablation study: name -> (groups, age, by_condition)
ABLATIONS: dict[str, tuple[tuple[str, ...], bool, bool]] = {
    "full": (FEATURE_SETS["rolling"][0], True, True),
    "no_age": (FEATURE_SETS["rolling"][0], False, True),
    "no_rolling_stats": (("cur",), True, True),
    "no_slope": (tuple(g for g in GROUPS if g != "slope15"), True, True),
    "no_change_from_start": (tuple(g for g in GROUPS if g != "d0"), True, True),
    "no_condition_normalisation": (FEATURE_SETS["rolling"][0], True, False),
}


def fit_gbm_variant(prep: Prepared, groups: tuple[str, ...], age: bool, name: str) -> Scorer:
    tr, va = prep.tables["train"], prep.tables["val"]
    return calibrate(fit_learned("gbm", tr, prep.cfg, groups, age, name), va)
