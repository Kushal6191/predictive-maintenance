"""Statistics on top of per-engine alert outcomes: engine bootstrap, headline test, calibration, error analysis."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alerts import Outcomes
from .config import Config
from .experiment import MethodRun
from .features import Table


# ---------------------------------------------------------------- bootstrap over engines
@dataclass
class Boot:
    """Resampled engine indices (B, E) and the matching count weights (B, E). Shared by all methods (paired)."""

    idx: np.ndarray
    W: np.ndarray

    @classmethod
    def make(cls, n_engines: int, n_boot: int, seed: int) -> "Boot":
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_engines, size=(n_boot, n_engines))
        W = np.stack([np.bincount(r, minlength=n_engines) for r in idx]).astype(float)
        return cls(idx, W)


def interval(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"))
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(x, [a, 100 - a])
    return float(lo), float(hi)


def boot_metrics(out: Outcomes, g: int, boot: Boot, ratio: float) -> dict[str, np.ndarray]:
    """Bootstrap distributions at threshold column g: recall, false alerts per engine, cost, median warning."""
    E = out.caught.shape[0]
    caught = out.caught[:, g].astype(float)
    fa = out.false_alerts[:, g].astype(float)
    recall = boot.W @ caught / E
    fa_b = boot.W @ fa / E
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN resample (nobody caught)
        warn = np.nanmedian(out.warning[boot.idx, g], axis=1)
    return {"recall": recall, "fa": fa_b, "cost": ratio * (1 - recall) + fa_b, "warn": warn}


def point_metrics(out: Outcomes, g: int, ratio: float) -> dict[str, float]:
    caught = out.caught[:, g]
    w = out.warning[caught, g]
    return {
        "recall": float(caught.mean()),
        "fa": float(out.false_alerts[:, g].mean()),
        "fa_total": int(out.false_alerts[:, g].sum()),
        "caught": int(caught.sum()),
        "missed": int((~caught).sum()),
        "cost": float(ratio * (1 - caught.mean()) + out.false_alerts[:, g].mean()),
        "warn": float(np.median(w)) if len(w) else float("nan"),
        "engines": int(len(caught)),
    }


def operating_point_rows(
    runs: dict[str, MethodRun], boot: Boot, cfg: Config, policy: str, ratio: float | None = None
) -> pd.DataFrame:
    """One row per method for a policy ('recall_target' or 'cost'): validation and test numbers, test with 95% CIs."""
    rows = []
    for name, r in runs.items():
        ch = r.recall_choice if policy == "recall_target" else r.cost_choices[ratio]
        rt = ratio if ratio is not None else cfg.cost_ratio
        v = point_metrics(r.val, ch.index, rt)
        row = {"method": name, "policy": policy if ratio is None else f"{policy}@{ratio:g}", "threshold": ch.threshold,
               "target_met_on_val": ch.target_met, "val_recall": v["recall"], "val_fa_per_engine": v["fa"], "val_median_warning": v["warn"]}
        if r.test is not None:
            t = point_metrics(r.test, ch.index, rt)
            b = boot_metrics(r.test, ch.index, boot, rt)
            row.update(
                test_recall=t["recall"], test_recall_lo=interval(b["recall"])[0], test_recall_hi=interval(b["recall"])[1],
                test_fa_per_engine=t["fa"], test_fa_lo=interval(b["fa"])[0], test_fa_hi=interval(b["fa"])[1],
                test_false_alerts=t["fa_total"], test_engines=t["engines"],
                test_median_warning=t["warn"], test_warn_lo=interval(b["warn"])[0], test_warn_hi=interval(b["warn"])[1],
                test_cost=t["cost"], test_cost_lo=interval(b["cost"])[0], test_cost_hi=interval(b["cost"])[1],
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the headline comparison (S1, S2)
def reduction_samples(model_fa: np.ndarray, comp_fa: np.ndarray) -> np.ndarray:
    """Relative false-alert reduction per bootstrap resample: 1 - model/comparator, NOT clipped.

    Undefined (NaN) in resamples where the comparator raises no false alerts. Intervals built from this are therefore
    conditional on the comparator having at least one false alert in the resample; the share of excluded resamples is
    reported next to every interval, and the paired absolute difference (always defined) is the primary statistic.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(comp_fa > 0, 1.0 - model_fa / comp_fa, np.nan)


def reduction_samples_original(model_fa: np.ndarray, comp_fa: np.ndarray) -> np.ndarray:
    """The convention used in the first (as-run) analysis, kept for audit: 0 or -1 when the comparator has none, and
    every ratio clipped at -1 (so 5 vs 1 false alerts scored -100% instead of -400%). The label 'conservative' was wrong."""
    with np.errstate(divide="ignore", invalid="ignore"):
        red = 1.0 - model_fa / comp_fa
    red = np.where(comp_fa > 0, red, np.where(model_fa > 0, -1.0, 0.0))
    return np.maximum(red, -1.0)


def poisson_interval(k: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) interval for an event count, as a count."""
    from scipy.stats import chi2

    a = 1 - level
    lo = 0.0 if k == 0 else chi2.ppf(a / 2, 2 * k) / 2
    return float(lo), float(chi2.ppf(1 - a / 2, 2 * k + 2) / 2)


def headline(model: MethodRun, comp: MethodRun, boot: Boot | None, cfg: Config) -> dict:
    """Model vs comparator at their validation-chosen recall-target thresholds, on test engines."""
    gm, gc = model.recall_choice.index, comp.recall_choice.index
    m, c = point_metrics(model.test, gm, cfg.cost_ratio), point_metrics(comp.test, gc, cfg.cost_ratio)
    red = 1.0 - m["fa"] / c["fa"] if c["fa"] > 0 else float("nan")
    res = {
        "model": model.name, "comparator": comp.name,
        "model_recall": m["recall"], "comp_recall": c["recall"], "recall_gap": m["recall"] - c["recall"],
        "model_fa_per_100": 100 * m["fa"], "comp_fa_per_100": 100 * c["fa"],
        "model_false_alerts": m["fa_total"], "comp_false_alerts": c["fa_total"],
        "reduction": red, "engines": m["engines"],
        "model_caught": m["caught"], "comp_caught": c["caught"], "model_missed": m["missed"], "comp_missed": c["missed"],
        "model_cost_total": cfg.cost_ratio * m["missed"] + m["fa_total"], "comp_cost_total": cfg.cost_ratio * c["missed"] + c["fa_total"],
        "model_cost_at_headline": (cfg.cost_ratio * m["missed"] + m["fa_total"]) / m["engines"],
        "comp_cost_at_headline": (cfg.cost_ratio * c["missed"] + c["fa_total"]) / c["engines"],
        "breakeven_miss_cost": _breakeven(m, c),
        "model_median_warning": m["warn"], "comp_median_warning": c["warn"],
        "matched": bool(abs(m["recall"] - c["recall"]) <= cfg.recall_tolerance + 1e-12),
        "s1_met": bool(np.isfinite(red) and red >= cfg.target_reduction - 1e-9 and abs(m["recall"] - c["recall"]) <= cfg.recall_tolerance + 1e-12),
    }
    if boot is not None:
        bm = boot_metrics(model.test, gm, boot, cfg.cost_ratio)
        bc = boot_metrics(comp.test, gc, boot, cfg.cost_ratio)
        red_b = reduction_samples(bm["fa"], bc["fa"])
        red_o = reduction_samples_original(bm["fa"], bc["fa"])
        res.update(
            reduction_lo=interval(red_b)[0], reduction_hi=interval(red_b)[1],
            reduction_orig_lo=interval(red_o)[0], reduction_orig_hi=interval(red_o)[1],
            resamples_comparator_zero=int((bc["fa"] <= 0).sum()), resamples=int(len(red_b)),
            resamples_model_zero=int((bm["fa"] <= 0).sum()),
            cost_at_headline_diff=(cfg.cost_ratio * (m["missed"] - c["missed"]) + m["fa_total"] - c["fa_total"]) / m["engines"],
            cost_at_headline_diff_lo=interval(bm["cost"] - bc["cost"])[0], cost_at_headline_diff_hi=interval(bm["cost"] - bc["cost"])[1],
            fa_diff_per_100=100 * (m["fa"] - c["fa"]),
            fa_diff_lo=100 * interval(bm["fa"] - bc["fa"])[0], fa_diff_hi=100 * interval(bm["fa"] - bc["fa"])[1],
            recall_gap_lo=interval(bm["recall"] - bc["recall"])[0], recall_gap_hi=interval(bm["recall"] - bc["recall"])[1],
            warn_diff=m["warn"] - c["warn"],
            warn_diff_lo=interval(bm["warn"] - bc["warn"])[0], warn_diff_hi=interval(bm["warn"] - bc["warn"])[1],
        )
        # S2 as declared: lower end of the interval of the reduction above 0 (no recall condition).
        res["s2_met"] = bool(res["reduction_lo"] > 0)
        res["s2_met_original_convention"] = bool(res["reduction_orig_lo"] > 0)
        res["s2_strict"] = bool(res["s1_met"] and res["reduction_lo"] > 0)  # supplementary: also needs S1 (as first run)
    return res


def _breakeven(m: dict, c: dict) -> float:
    """Cost of a missed failure (in false-alert units) at which the two headline operating points cost the same.

    NaN when one point has both fewer misses and fewer false alerts (it is cheaper at every miss cost) or neither.
    The model is the cheaper one below this value when it has more misses and fewer false alerts.
    """
    d_miss, d_fa = m["missed"] - c["missed"], c["fa_total"] - m["fa_total"]
    return float(d_fa / d_miss) if d_miss > 0 and d_fa > 0 else float("nan")


def cost_comparison(model: MethodRun, comp: MethodRun, boot: Boot, cfg: Config) -> dict:
    """S5: mean test cost at r = cfg.cost_ratio, each method at the threshold that minimises its validation cost."""
    r = cfg.cost_ratio
    gm, gc = model.cost_choices[r].index, comp.cost_choices[r].index
    m, c = point_metrics(model.test, gm, r), point_metrics(comp.test, gc, r)
    bm, bc = boot_metrics(model.test, gm, boot, r), boot_metrics(comp.test, gc, boot, r)
    lo, hi = interval(bm["cost"] - bc["cost"])
    return {"model_cost": m["cost"], "comp_cost": c["cost"], "cost_diff": m["cost"] - c["cost"], "cost_diff_lo": lo, "cost_diff_hi": hi,
            "model_cost_recall": m["recall"], "comp_cost_recall": c["recall"], "model_cost_fa": m["fa"], "comp_cost_fa": c["fa"],
            # S5 as declared: lower mean test cost (point estimate). Supplementary: whole interval below 0.
            "s5_met": bool(m["cost"] < c["cost"]), "s5_strict": bool(hi < 0)}


def _select_under_floor(W: np.ndarray, caught: np.ndarray, fa: np.ndarray, floor: float):
    """For each weight row: the threshold column with the fewest false alerts among those whose recall reaches `floor`.

    Ties: most recall, then the highest threshold (grid columns ascend). Returns (column, recall, false alerts per
    engine, feasible) arrays. Integer counts keep the comparison exact.
    """
    E = caught.shape[0]
    rec_n, fa_n = W @ caught.astype(float), W @ fa.astype(float)  # integer-valued
    feasible = rec_n >= floor * E - 1e-9
    key = np.where(feasible, fa_n * (E + 1) - rec_n, np.inf)
    G = key.shape[1]
    col = G - 1 - np.argmin(key[:, ::-1], axis=1)  # last minimum = highest threshold
    r = np.arange(len(W))
    ok = feasible.any(axis=1)
    return col, rec_n[r, col] / E, fa_n[r, col] / E, ok


def floor_selected_on_test(
    runs: dict[str, MethodRun], comp: str, boot: Boot, levels: tuple[float, ...]
) -> pd.DataFrame:
    """Exploratory, test-selected: fewest TEST false alerts subject to a TEST recall floor, per method.

    The threshold is chosen on the test outcomes themselves (and re-chosen inside every bootstrap resample), so this is a
    description of the test trade-off curve, not an out-of-sample result. The achieved recall is reported, not discarded.
    `feasible_share` is the share of resamples in which any threshold reaches the floor; intervals use feasible resamples.
    Differences against the comparator use resamples where both are feasible.
    """
    E = next(iter(runs.values())).test.caught.shape[0]
    one = np.ones((1, E))
    sel = {}
    for n, r in runs.items():
        o = r.test
        sel[n] = {lv: (_select_under_floor(one, o.caught, o.false_alerts, lv), _select_under_floor(boot.W, o.caught, o.false_alerts, lv)) for lv in levels}
    rows = []
    for n, r in runs.items():
        o = r.test
        for lv in levels:
            (c0, rec0, fa0, ok0), (cb, recb, fab, okb) = sel[n][lv]
            (cc0, crec0, cfa0, cok0), (ccb, crecb, cfab, cokb) = sel[comp][lv]
            both = okb & cokb
            rows.append({
                "method": n, "recall_floor": lv, "feasible": bool(ok0[0]),
                "selected_threshold": float(o.thresholds[c0[0]]) if ok0[0] else np.nan,
                "achieved_recall": float(rec0[0]) if ok0[0] else np.nan,
                "false_alerts": int(round(fa0[0] * E)) if ok0[0] else -1,
                "feasible_share": float(okb.mean()),
                "fa_per_engine_lo": interval(fab[okb])[0], "fa_per_engine_hi": interval(fab[okb])[1],
                "achieved_recall_lo": interval(recb[okb])[0], "achieved_recall_hi": interval(recb[okb])[1],
                "recall_diff_vs_comparator": float(rec0[0] - crec0[0]) if ok0[0] and cok0[0] else np.nan,
                "recall_diff_lo": interval((recb - crecb)[both])[0], "recall_diff_hi": interval((recb - crecb)[both])[1],
                "fa_diff_vs_comparator_per_100": float(100 * (fa0[0] - cfa0[0])) if ok0[0] and cok0[0] else np.nan,
                "fa_diff_lo_per_100": 100 * interval((fab - cfab)[both])[0], "fa_diff_hi_per_100": 100 * interval((fab - cfab)[both])[1],
                "both_feasible_share": float(both.mean()),
            })
    return pd.DataFrame(rows)


def sparse_event_summary(model: MethodRun, comp: MethodRun, engines: np.ndarray, subsets: np.ndarray, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Per-engine paired false-alert counts at the headline operating points, and what a few engines contribute."""
    gm, gc = model.recall_choice.index, comp.recall_choice.index
    fm, fc = model.test.false_alerts[:, gm], comp.test.false_alerts[:, gc]
    cm, cc = model.test.caught[:, gm], comp.test.caught[:, gc]
    df = pd.DataFrame({"engine": engines, "subset": subsets, "model_false_alerts": fm, "comp_false_alerts": fc,
                       "model_caught": cm, "comp_caught": cc})
    E = len(df)

    def stats(mask: np.ndarray) -> tuple[float, float]:
        a, b = fm[mask].sum(), fc[mask].sum()
        return float(b - a), (float(1 - a / b) if b > 0 else float("nan"))

    full_diff, full_red = stats(np.ones(E, bool))
    loo = [stats(np.arange(E) != i) for i in range(E)]
    red = np.array([x[1] for x in loo])
    diff = np.array([x[0] for x in loo])
    mlo, mhi = poisson_interval(int(fm.sum())), poisson_interval(int(fc.sum()))
    out = {
        "engines": E,
        "model_false_alerts": int(fm.sum()), "comp_false_alerts": int(fc.sum()),
        "model_engines_with_false_alert": int((fm > 0).sum()), "comp_engines_with_false_alert": int((fc > 0).sum()),
        "engines_with_false_alert_in_both": int(((fm > 0) & (fc > 0)).sum()),
        "model_fa_per_100_exact_lo": 100 * mlo[0] / E, "model_fa_per_100_exact_hi": 100 * mlo[1] / E,
        "comp_fa_per_100_exact_lo": 100 * mhi[0] / E, "comp_fa_per_100_exact_hi": 100 * mhi[1] / E,
        "loo_reduction_min": float(np.nanmin(red)), "loo_reduction_max": float(np.nanmax(red)),
        "loo_difference_min": float(diff.min()), "loo_difference_max": float(diff.max()),
        "loo_worst_engine": str(engines[int(np.nanargmin(red))]),
        "full_reduction": full_red, "full_difference": full_diff,
    }
    return df, out


def warning_extras(runs: dict[str, MethodRun], model: str, comp: str, boot: Boot, ks: tuple[int, ...] = (10, 20, 30, 40)) -> tuple[pd.DataFrame, dict]:
    """Share of ALL failures caught with at least k cycles of warning, and the paired warning gap on engines both caught."""
    E = runs[model].test.caught.shape[0]
    rows = []
    for n, r in runs.items():
        w = r.test.warning[:, r.recall_choice.index]
        row = {"method": n, "caught": int(np.isfinite(w).sum())}
        for k in ks:
            ind = np.nan_to_num(w, nan=-1.0) >= k
            b = boot.W @ ind.astype(float) / E
            row[f"share_caught_with_{k}plus_cycles"] = float(ind.mean())
            row[f"share_{k}_lo"], row[f"share_{k}_hi"] = interval(b)
        rows.append(row)
    wm = runs[model].test.warning[:, runs[model].recall_choice.index]
    wc = runs[comp].test.warning[:, runs[comp].recall_choice.index]
    d = wm - wc  # NaN unless both caught
    both = np.isfinite(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        bd = np.nanmedian(d[boot.idx], axis=1)
    extra = {"engines_caught_by_both": int(both.sum()), "model_only": int((np.isfinite(wm) & ~np.isfinite(wc)).sum()),
             "comp_only": int((~np.isfinite(wm) & np.isfinite(wc)).sum()),
             "paired_median_warning_diff": float(np.median(d[both])) if both.any() else float("nan"),
             "paired_median_warning_diff_lo": interval(bd)[0], "paired_median_warning_diff_hi": interval(bd)[1]}
    return pd.DataFrame(rows), extra


def recall_nonmonotone(out: Outcomes) -> dict:
    """Recall should fall as the threshold rises; the lockout can break this. Share of adjacent threshold pairs where it rises."""
    rec = out.recall()
    d = np.diff(rec)
    return {"pairs": int(len(d)), "pairs_where_recall_rises": int((d > 1e-12).sum()), "largest_rise": float(d.max()) if len(d) else 0.0}


def cost_scenarios(model: MethodRun, comp: MethodRun, cfg: Config, policy: str) -> pd.DataFrame:
    """Total test cost per engine under extra cost components, model vs comparator at one policy's thresholds.

    Abstract model, not measured costs. Units are false-alert (inspection) costs. A caught failure costs `c_pm` (the
    planned repair) plus `c_life` per warning cycle (remaining life thrown away); with inspection accuracy q a real
    alert is only acted on with probability q, otherwise it is a missed failure (cost r). A false alert costs 1.
    """
    r = cfg.cost_ratio
    rows = []
    for name, run in (("model", model), ("comparator", comp)):
        ch = run.recall_choice if policy == "recall_target" else run.cost_choices[r]
        o = run.test.at(ch.index)
        caught, fa, w = o.caught[:, 0], o.false_alerts[:, 0], np.nan_to_num(o.warning[:, 0])
        rows.append((name, caught, fa, w))
    out = []
    for c_pm in (0.0, 1.0, 5.0):
        for q in (1.0, 0.9, 0.8):
            for c_life in (0.0, 0.02, 0.1):
                tot = {}
                for name, caught, fa, w in rows:
                    per = np.where(caught, q * (c_pm + c_life * w) + (1 - q) * r, r) + fa
                    tot[name] = float(per.mean())
                out.append({"policy": policy, "planned_repair_cost": c_pm, "inspection_accuracy": q, "life_cost_per_cycle": c_life,
                            "model_cost_per_engine": tot["model"], "comparator_cost_per_engine": tot["comparator"],
                            "difference": tot["model"] - tot["comparator"]})
    return pd.DataFrame(out)


def cost_policy_rule_comparison(runs: dict[str, MethodRun], model: str, rules: tuple[str, ...], boot: Boot, cfg: Config) -> pd.DataFrame:
    """For each r: the rule with the lowest VALIDATION cost (at its own cost-optimal threshold) vs the model, on test."""
    rows = []
    for r in cfg.cost_ratios:
        val_cost = {n: runs[n].val.cost(r)[runs[n].cost_choices[r].index] for n in rules}
        best = min(rules, key=lambda n: (val_cost[n], n))
        gm, gb = runs[model].cost_choices[r].index, runs[best].cost_choices[r].index
        m, b = point_metrics(runs[model].test, gm, r), point_metrics(runs[best].test, gb, r)
        bm, bb = boot_metrics(runs[model].test, gm, boot, r), boot_metrics(runs[best].test, gb, boot, r)
        lo, hi = interval(bm["cost"] - bb["cost"])
        rows.append({"cost_ratio": r, "rule_chosen_on_validation": best, "model_cost": m["cost"], "rule_cost": b["cost"],
                     "difference": m["cost"] - b["cost"], "diff_lo": lo, "diff_hi": hi, "model_recall": m["recall"], "rule_recall": b["recall"],
                     "model_false_alerts": m["fa_total"], "rule_false_alerts": b["fa_total"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- calibration
def calibration(prob: np.ndarray, y: np.ndarray, bounds: np.ndarray, boot: Boot | None, n_bins: int = 10) -> dict:
    """Brier, log loss and ECE (equal-frequency bins fixed on this table), with engine-bootstrap intervals."""
    E = len(bounds)
    eng = np.repeat(np.arange(E), bounds[:, 1] - bounds[:, 0])
    edges = np.quantile(prob, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges[1:-1], prob, side="right"), 0, n_bins - 1)
    key = eng * n_bins + b
    shape = (E, n_bins)
    n = np.bincount(key, minlength=E * n_bins).reshape(shape).astype(float)
    sp = np.bincount(key, weights=prob, minlength=E * n_bins).reshape(shape)
    sy = np.bincount(key, weights=y, minlength=E * n_bins).reshape(shape)
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    sq = np.bincount(eng, weights=(prob - y) ** 2, minlength=E)
    ll = np.bincount(eng, weights=-(y * np.log(p) + (1 - y) * np.log(1 - p)), minlength=E)
    cnt = np.bincount(eng, minlength=E).astype(float)

    def stats(w: np.ndarray) -> tuple[float, float, float]:
        N = w @ cnt
        ece = np.abs(w @ sy - w @ sp).sum() / N
        return float(ece), float(w @ sq / N), float(w @ ll / N)

    ece, brier, logloss = stats(np.ones(E))
    out = {"ece": ece, "brier": brier, "log_loss": logloss, "n_rows": int(cnt.sum())}
    if boot is not None:
        bs = np.array([stats(w) for w in boot.W])
        for i, k in enumerate(("ece", "brier", "log_loss")):
            out[f"{k}_lo"], out[f"{k}_hi"] = interval(bs[:, i])
    nb, spb, syb = n.sum(0), sp.sum(0), sy.sum(0)
    safe = np.where(nb > 0, nb, 1.0)
    out["bins"] = pd.DataFrame({"bin": np.arange(n_bins), "rows": nb.astype(int), "mean_predicted": spb / safe, "observed_rate": syb / safe})
    return out


# ---------------------------------------------------------------- error analysis
def alert_events(score: np.ndarray, rul: np.ndarray, bounds: np.ndarray, thr: float, cfg: Config) -> pd.DataFrame:
    """Every alert at one threshold: engine index, cycle position, RUL, and kind (false, caught, late)."""
    rows = []
    for e, (s, t) in enumerate(bounds):
        idx = np.flatnonzero(score[s:t] >= thr)
        i = 0
        while True:
            k = np.searchsorted(idx, i)
            if k == len(idx):
                break
            c = idx[k]
            r = int(rul[s + c])
            if r <= cfg.horizon:
                rows.append((e, int(c), r, "caught" if r >= cfg.min_lead else "late"))
                break
            rows.append((e, int(c), r, "false"))
            i = c + cfg.lockout
    df = pd.DataFrame(rows, columns=["engine_idx", "cycle_idx", "rul", "kind"])
    return df.astype({"engine_idx": int, "cycle_idx": int, "rul": int, "kind": object})  # stable dtypes even when empty


def by_group(out: Outcomes, g: int, groups: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in sorted(set(groups)):
        m = groups == k
        c = out.caught[m, g]
        w = out.warning[m, g][c]
        rows.append({"group": k, "engines": int(m.sum()), "recall": float(c.mean()), "fa_per_engine": float(out.false_alerts[m, g].mean()),
                     "median_warning": float(np.median(w)) if len(w) else float("nan")})
    return pd.DataFrame(rows)


def life_terciles(table: Table) -> np.ndarray:
    """Label each engine short / medium / long by the tercile of its life, from the table's own engines."""
    life = np.array([table.cycle[e - 1] for s, e in table.bounds])
    lo, hi = np.quantile(life, [1 / 3, 2 / 3])
    return np.where(life <= lo, "short", np.where(life <= hi, "medium", "long"))


# ---------------------------------------------------------------- calibration detail
def calib_stats(prob: np.ndarray, y: np.ndarray, eng: np.ndarray, mask: np.ndarray, engine_weighted: bool = False, n_bins: int = 10) -> dict:
    """ECE (equal-frequency bins), Brier, log loss, calibration slope and intercept on the rows selected by `mask`.

    Ties can merge bins, so the number of non-empty bins is returned. `engine_weighted` gives each engine equal total
    weight instead of weighting by how many cycles it ran.
    """
    from sklearn.linear_model import LogisticRegression

    p, t, e = prob[mask], y[mask].astype(float), eng[mask]
    if len(p) == 0:
        return {k: np.nan for k in ("ece", "effective_bins", "brier", "log_loss", "slope", "intercept")} | {"rows": 0, "engines": 0}
    if engine_weighted:
        cnt = np.bincount(e, minlength=e.max() + 1)
        w = 1.0 / cnt[e]
    else:
        w = np.ones(len(p))
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, max(len(edges) - 2, 0))
    nb = len(edges) - 1
    ece = sum(abs((w[b == k] * (t[b == k] - p[b == k])).sum()) for k in range(nb)) / w.sum()
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    brier = float((w * (p - t) ** 2).sum() / w.sum())
    ll = float((w * -(t * np.log(pc) + (1 - t) * np.log(1 - pc))).sum() / w.sum())
    slope = intercept = np.nan
    if 0 < t.sum() < len(t):
        z = np.log(pc / (1 - pc))[:, None]
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, t)
        slope, intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return {"ece": float(ece), "effective_bins": int(len(np.unique(b))), "brier": brier, "log_loss": ll, "slope": slope,
            "intercept": intercept, "rows": int(len(p)), "engines": int(len(np.unique(e)))}


def in_service_mask(events: pd.DataFrame, bounds: np.ndarray) -> np.ndarray:
    """Rows an engine would actually produce while in service: up to and including its first terminal alert (catch or late)."""
    mask = np.ones(int(bounds[-1, 1]), dtype=bool)
    term = events[events["kind"].isin(["caught", "late"])]
    for e, c in zip(term["engine_idx"], term["cycle_idx"]):
        s, t = bounds[e]
        mask[s + c + 1 : t] = False
    return mask
