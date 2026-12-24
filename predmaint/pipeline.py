"""Run every analysis and return the results as plain tables. `report.py` writes them to disk.

Modes: 'full' uses all 709 engines and scores the held-out test engines. 'dev' and 'fast' drop the
primary test engines entirely (so development and tests never see them); 'fast' also shrinks the
fleet and the models so the test suite can run the whole pipeline in seconds.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import analysis as an
from .alerts import choose_recall_target, compute_outcomes
from .config import DEFAULT, Config
from .data import load_fleet, validate_fleet
from .experiment import ABLATIONS, MethodRun, Prepared, fit_gbm_variant, pick_comparator, prepare, run_methods, run_scorer
from .features import GROUPS
from .alerts import exact_grid, threshold_grid
from .models import ALL_METHODS, EXTRA_METHODS, LABELS, RULE_METHODS, sigmoid
from .splits import split_engines

PRIMARY = "gbm_rolling"
RECALL_SWEEP = (0.80, 0.85, 0.90, 0.95, 0.98)
MATCH_LEVELS = (0.80, 0.90, 0.95, 0.98)


def fleet_for_mode(mode: str) -> tuple[pd.DataFrame, Config]:
    cfg = DEFAULT
    fleet = load_fleet()
    validate_fleet(fleet)
    if mode == "full":
        return fleet, cfg
    primary = fleet["engine"].map(split_engines(fleet, cfg.split_seed, cfg.frac_train, cfg.frac_val))
    fleet = fleet[primary != "test"].reset_index(drop=True)  # primary test engines never enter dev or fast runs
    if mode == "fast":
        keep = sorted(fleet["engine"].unique())[::3]
        fleet = fleet[fleet["engine"].isin(keep)].reset_index(drop=True)
        cfg = cfg.with_(gbm_iter=15, n_boot=100, n_resplits=2, grid_points=60)
    return fleet, cfg


def headline_run(cfg: Config, fleet: pd.DataFrame, boot: an.Boot | None, split_seed: int | None = None):
    """Rules plus the rolling-feature model under one setting; returns (headline dict, runs, comparator)."""
    prep = prepare(cfg, fleet, with_test=True, split_seed=split_seed)
    runs = run_methods(prep, RULE_METHODS + (PRIMARY,))
    comp = pick_comparator(runs)
    b = boot if boot is not None and boot.idx.shape[1] == len(prep.tables["test"].bounds) else None
    return an.headline(runs[PRIMARY], runs[comp], b, cfg), runs, comp


def rechoose(run: MethodRun, target: float, tie: str = "high") -> MethodRun:
    return replace(run, recall_choice=choose_recall_target(run.val, target, tie))


def settings_grid(cfg: Config, fast: bool) -> list[tuple[str, Config, bool]]:
    g = [
        ("primary (H 50, L_min 10, lockout 20)", cfg, False),
        ("H 30", cfg.with_(horizon=30), False),
        ("H 75", cfg.with_(horizon=75), False),
        ("L_min 5", cfg.with_(min_lead=5), False),
        ("L_min 20", cfg.with_(min_lead=20), False),
        ("lockout 10", cfg.with_(lockout=10), False),
        ("lockout 40", cfg.with_(lockout=40), False),
        ("H 100, L_min 30 (added after validation results)", cfg.with_(horizon=100, min_lead=30), True),
    ]
    return g[:3] if fast else g


def compute_all(mode: str = "full") -> dict:
    fleet, cfg = fleet_for_mode(mode)
    fast = mode == "fast"
    prep = prepare(cfg, fleet, with_test=True)
    runs = run_methods(prep, ALL_METHODS)
    comp = pick_comparator(runs)
    test = prep.tables["test"]
    boot = an.Boot.make(len(test.bounds), cfg.n_boot, cfg.boot_seed)
    R: dict = {"cfg": cfg, "mode": mode, "prep": prep, "runs": runs, "comparator": comp, "boot": boot}

    # operating points
    ops = [an.operating_point_rows(runs, boot, cfg, "recall_target")]
    for r in cfg.cost_ratios:
        ops.append(an.operating_point_rows(runs, boot, cfg, "cost", r))
    R["operating_points"] = pd.concat(ops, ignore_index=True)

    # headline against the comparator, and against every other method
    R["headline"] = {**an.headline(runs[PRIMARY], runs[comp], boot, cfg), **an.cost_comparison(runs[PRIMARY], runs[comp], boot, cfg)}
    R["vs_all"] = pd.DataFrame(
        [{**{"baseline": n}, **an.headline(runs[PRIMARY], runs[n], boot, cfg)} for n in ALL_METHODS if n != PRIMARY]
    )
    R["matched_curve"] = an.floor_selected_on_test(runs, comp, boot, MATCH_LEVELS)

    # recall-target sensitivity: comparator re-picked on validation each time
    rows = []
    for tgt in RECALL_SWEEP:
        rr = {n: rechoose(r, tgt) for n, r in runs.items()}
        c = pick_comparator(rr)
        h = an.headline(rr[PRIMARY], rr[c], boot, cfg)
        rows.append({"recall_target": tgt, "comparator": c, **h})
    R["recall_sweep"] = pd.DataFrame(rows)

    # tie-break variant (added after the test run, exploratory): among thresholds with equal fewest false alerts,
    # keep the lowest threshold (most recall) instead of the highest
    rows = []
    for tie in ("high", "low"):
        rr = {n: rechoose(r, cfg.recall_target, tie) for n, r in runs.items()}
        c = pick_comparator(rr)
        h = an.headline(rr[PRIMARY], rr[c], boot, cfg)
        rows.append({"tie_break": tie, "comparator": c, "model_val_recall": float(rr[PRIMARY].val.recall()[rr[PRIMARY].recall_choice.index]),
                     "comp_val_recall": float(rr[c].val.recall()[rr[c].recall_choice.index]), **h})
    R["tie_break"] = pd.DataFrame(rows)

    # cost framing with S5 per ratio (model vs the comparator chosen for the recall-target policy)
    rows = []
    for r in cfg.cost_ratios:
        for n, run in runs.items():
            g = run.cost_choices[r].index
            b = an.boot_metrics(run.test, g, boot, r)
            p = an.point_metrics(run.test, g, r)
            rows.append({"ratio": r, "method": n, "cost": p["cost"], "cost_lo": an.interval(b["cost"])[0], "cost_hi": an.interval(b["cost"])[1],
                         "recall": p["recall"], "fa_per_engine": p["fa"]})
    R["cost_sweep"] = pd.DataFrame(rows)
    never = []
    for r in cfg.cost_ratios:
        never.append({"ratio": r, "never_alert_cost": r * 1.0})
    R["never_alert"] = pd.DataFrame(never)

    # calibration on test (and validation, which the calibrator was fitted on)
    cal_rows, cal_bins = [], []
    for n in ("logreg_current", "logreg_rolling", "gbm_current", "gbm_rolling"):
        sc = runs[n].scorer
        for split, tab in (("test", test), ("val", prep.tables["val"])):
            for kind, p in (("uncalibrated", sigmoid(sc.raw(tab))), ("platt_on_validation", sc.proba(tab))):
                c = an.calibration(p, tab.y.astype(float), tab.bounds, boot if split == "test" else None)
                cal_rows.append({"method": n, "split": split, "probabilities": kind, **{k: v for k, v in c.items() if k != "bins"}})
                if split == "test":
                    cal_bins.append(c["bins"].assign(method=n, probabilities=kind))
    R["calibration"] = pd.DataFrame(cal_rows)
    R["calibration_bins"] = pd.concat(cal_bins, ignore_index=True)
    R["row_auc"] = pd.DataFrame(
        [{"method": n, "val_auc": roc_auc_score(prep.tables["val"].y, r.score_val), "test_auc": roc_auc_score(test.y, r.score_test)} for n, r in runs.items()]
    )

    # ablations (test, descriptive)
    ab_rows = []
    full_run = None
    preps = {True: prep, False: prepare(cfg, fleet, with_test=True, by_condition=False)}
    assert np.array_equal(preps[False].tables["test"].engine, test.engine)  # same engines, same order
    for name, (groups, age, by_cond) in ABLATIONS.items():
        p = preps[by_cond]
        run = runs[PRIMARY] if name == "full" else run_scorer(fit_gbm_variant(p, groups, age, name), p)
        full_run = run if name == "full" else full_run
        g = run.recall_choice.index
        pm = an.point_metrics(run.test, g, cfg.cost_ratio)
        bm = an.boot_metrics(run.test, g, boot, cfg.cost_ratio)
        bf = an.boot_metrics(full_run.test, full_run.recall_choice.index, boot, cfg.cost_ratio)
        pf = an.point_metrics(full_run.test, full_run.recall_choice.index, cfg.cost_ratio)
        ab_rows.append({
            "variant": name, "n_features": run.scorer.info.get("n_features"), "val_recall": an.point_metrics(run.val, g, cfg.cost_ratio)["recall"],
            "test_recall": pm["recall"], "test_fa_per_100": 100 * pm["fa"], "test_median_warning": pm["warn"],
            "test_auc": roc_auc_score(test.y, run.score_test),
            "fa_per_100_minus_full": 100 * (pm["fa"] - pf["fa"]),
            "fa_diff_lo": 100 * an.interval(bm["fa"] - bf["fa"])[0], "fa_diff_hi": 100 * an.interval(bm["fa"] - bf["fa"])[1],
            "recall_minus_full": pm["recall"] - pf["recall"],
            "recall_diff_lo": an.interval(bm["recall"] - bf["recall"])[0], "recall_diff_hi": an.interval(bm["recall"] - bf["recall"])[1],
        })
    R["ablation"] = pd.DataFrame(ab_rows)

    # permutation importance by feature group (validation rows, rolling GBM)
    val = prep.tables["val"]
    rng = np.random.default_rng(cfg.model_seed)
    base = roc_auc_score(val.y, runs[PRIMARY].scorer.raw(val))
    imp = []
    from copy import copy
    for grp in GROUPS + ("age",):
        cols = [j for j, nm in enumerate(val.names) if (nm == "age" if grp == "age" else nm.endswith("__" + grp))]
        drops = []
        for _ in range(3):
            t2 = copy(val)
            X = val.X.copy()
            X[:, cols] = X[rng.permutation(len(X))][:, cols]
            t2.X = X
            drops.append(base - roc_auc_score(val.y, runs[PRIMARY].scorer.raw(t2)))
        imp.append({"feature_group": grp, "val_auc_drop": float(np.mean(drops))})
    R["importance"] = pd.DataFrame(imp).sort_values("val_auc_drop", ascending=False, kind="mergesort")
    R["importance_base_auc"] = base

    # sensitivity of the headline to the alert definition
    rows = []
    for label, c2, post in settings_grid(cfg, fast):
        h, rr, cm = (R["headline"], runs, comp) if c2 == cfg else headline_run(c2, fleet, boot)
        rows.append({"setting": label, "post_hoc_addition": post, "comparator": cm, **h})
    R["sensitivity"] = pd.DataFrame(rows)

    # other random engine splits (descriptive)
    rows = []
    for i in range(cfg.n_resplits):
        seed = 1000 + i
        h, rr, cm = headline_run(cfg, fleet, None, split_seed=seed)
        rows.append({"split_seed": seed, "comparator": cm, "comparator_zero_false_alerts": h["comp_false_alerts"] == 0,
                     "platt_coef": rr[PRIMARY].scorer.info["platt_coef"], **h})
    R["resplits"] = pd.DataFrame(rows)

    # error analysis at the recall-target operating points
    subset = np.array([test.subset[s] for s, e in test.bounds])
    life = np.array([test.cycle[e - 1] for s, e in test.bounds])
    terc = an.life_terciles(test)
    sub_rows, ter_rows = [], []
    for n in (PRIMARY, comp, "logreg_rolling", "gbm_current"):
        o, g = runs[n].test, runs[n].recall_choice.index
        sub_rows.append(an.by_group(o, g, subset).assign(method=n))
        ter_rows.append(an.by_group(o, g, terc).assign(method=n))
    R["by_subset"] = pd.concat(sub_rows, ignore_index=True)
    R["by_life"] = pd.concat(ter_rows, ignore_index=True)
    ev = []
    for n in (PRIMARY, comp):
        r = runs[n]
        e = an.alert_events(r.score_test, test.rul, test.bounds, r.recall_choice.threshold, cfg)
        e["engine"] = test.engines[e["engine_idx"].to_numpy()]
        e["method"] = n
        ev.append(e.drop(columns=["engine_idx"]))
    R["events"] = pd.concat(ev, ignore_index=True)
    miss = []
    evs = R["events"]
    for n in (PRIMARY, comp):
        r = runs[n]
        caught = r.test.caught[:, r.recall_choice.index]
        for k in np.flatnonzero(~caught):
            kinds = set(evs[(evs["method"] == n) & (evs["engine"] == test.engines[k])]["kind"])
            cat = ("false alerts, then late" if {"false", "late"} <= kinds else "late only" if "late" in kinds
                   else "false alerts only" if "false" in kinds else "never alerted")
            miss.append({"method": n, "engine": str(test.engines[k]), "subset": str(subset[k]), "life_cycles": int(life[k]), "outcome": cat})
    R["missed"] = pd.DataFrame(miss, columns=["method", "engine", "subset", "life_cycles", "outcome"])

    # ---- added after the test run (reviewer findings): all exploratory or corrective, none changes the primary result
    # H4/M8: both cost views, break-even miss cost, cost-model sensitivity
    R["cost_scenarios"] = pd.concat([an.cost_scenarios(runs[PRIMARY], runs[comp], cfg, pol) for pol in ("recall_target", "cost")], ignore_index=True)
    R["cost_policy_rule"] = an.cost_policy_rule_comparison(runs, PRIMARY, RULE_METHODS, boot, cfg)
    # H5: sparse events
    R["paired_fa"], R["sparse"] = an.sparse_event_summary(runs[PRIMARY], runs[comp], test.engines, subset, cfg)
    # M5: warning shares and paired warning gap
    R["warning_shares"], R["warning_paired"] = an.warning_extras(runs, PRIMARY, comp, boot)
    # M3: recall is not monotone in the threshold (validation outcomes)
    R["nonmonotone"] = pd.DataFrame([{"method": n, **an.recall_nonmonotone(r.val)} for n, r in runs.items()])
    # H6: threshold-grid resolution, validation only; and the exact-breakpoint amendment (post-test)
    gr = []
    for n, r in runs.items():
        sv = r.score_val
        for label, g in (("300 quantiles (as run)", threshold_grid(sv, 300)), ("1000 quantiles", threshold_grid(sv, 1000)), ("3000 quantiles", threshold_grid(sv, 3000)), ("exhaustive (every distinct score)", exact_grid(sv))):
            o = compute_outcomes(sv, prep.tables["val"].rul, prep.tables["val"].bounds, g, cfg)
            ch = choose_recall_target(o, cfg.recall_target)
            from .alerts import choose_min_cost
            cm_ = choose_min_cost(o, cfg.cost_ratio)
            gr.append({"method": n, "grid": label, "thresholds": len(g), "val_recall": float(o.recall()[ch.index]), "val_false_alerts_per_engine": float(o.fa_per_engine()[ch.index]),
                       "target_met": ch.target_met, "threshold": ch.threshold, "val_cost_at_cost_choice": float(o.cost(cfg.cost_ratio)[cm_.index])})
    R["grid_resolution"] = pd.DataFrame(gr)
    ex_runs = {n: run_scorer(runs[n].scorer, prep, exact=True) for n in RULE_METHODS + (PRIMARY,)}
    ex_comp = pick_comparator(ex_runs)
    R["exact"] = {"comparator": ex_comp, "headline": {**an.headline(ex_runs[PRIMARY], ex_runs[ex_comp], boot, cfg), **an.cost_comparison(ex_runs[PRIMARY], ex_runs[ex_comp], boot, cfg)},
                  "same_choice": {n: bool(ex_runs[n].recall_choice.threshold == runs[n].recall_choice.threshold) for n in ex_runs}}
    del ex_runs
    # M1/M6: supplementary models, test-evaluated but not used to select anything
    xruns = run_methods(prep, EXTRA_METHODS)
    R["supp_ops"] = an.operating_point_rows(xruns, boot, cfg, "recall_target")
    supp = []
    for n, xr in xruns.items():
        for other in (comp, PRIMARY):
            pair = {**runs, **xruns}
            supp.append({"candidate": n, "against": other, **an.headline(xr, pair[other], boot, cfg)})
    R["supp_headline"] = pd.DataFrame(supp)
    R["tuned_info"] = xruns["tuned_rule"].scorer.info
    allruns = {**runs, **xruns}
    # M4: calibration detail
    crow, srow = [], []
    for n in ("logreg_current", "logreg_rolling", "gbm_current", "gbm_rolling", "gbm_rolling_actionable"):
        r = allruns[n]
        sc = r.scorer
        prob, logit = sc.proba(test), sc.score(test)
        eng = np.repeat(np.arange(len(test.bounds)), test.bounds[:, 1] - test.bounds[:, 0])
        ev_n = an.alert_events(r.score_test, test.rul, test.bounds, r.recall_choice.threshold, cfg)
        scopes = {"all rows": np.ones(len(prob), bool), "actionable rows (RUL >= min lead)": test.rul >= cfg.min_lead,
                  "in-service rows (up to first catch or late alert)": an.in_service_mask(ev_n, test.bounds),
                  "rows near the alert threshold (log-odds within 1)": np.abs(logit - r.recall_choice.threshold) <= 1.0}
        for sname, mk in scopes.items():
            for wt in (False, True):
                crow.append({"method": n, "scope": sname, "weighting": "engine" if wt else "row", **an.calib_stats(prob, test.y, eng, mk, wt)})
        for sub in sorted(set(test.subset)):
            srow.append({"method": n, "subset": sub, **an.calib_stats(prob, test.y, eng, test.subset == sub)})
    R["calibration_detail"] = pd.DataFrame(crow)
    R["calibration_subset"] = pd.DataFrame(srow)
    R["platt_min_coef"] = min(r.scorer.info["platt_coef"] for r in allruns.values() if "platt_coef" in r.scorer.info)
    R["test_engines"] = pd.DataFrame({"engine": test.engines, "subset": subset, "life_cycles": life, "life_group": terc})
    R["split_table"] = pd.DataFrame(sorted(prep.split.items()), columns=["engine", "split"])
    R["sensors"] = prep.norm.sensors_
    return R
