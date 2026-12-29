"""Write every output: CSVs, JSON, SVG charts, the Markdown report, the README results block, the manifest."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from . import charts
from .config import ROOT
from .models import LABELS, RULE_METHODS
from .pipeline import PRIMARY, compute_all

ROUND = 4
README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"
SOURCE_FILES = sorted(p.name for p in (ROOT / "predmaint").glob("*.py"))


# ---------------------------------------------------------------- formatting
def _f(x, d=2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def _pct(x, d=0) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def _ci(lo, hi, d=2, pct=False) -> str:
    g = (lambda v: _pct(v, d)) if pct else (lambda v: _f(v, d))
    return f"{g(lo)} to {g(hi)}"


def md_table(rows: list[list[str]], header: list[str], align: list[str] | None = None) -> str:
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _name(n: str) -> str:
    return LABELS.get(n, n)


# ---------------------------------------------------------------- results block (also pasted into the README)
def results_block(R: dict) -> str:
    cfg, h, runs, comp = R["cfg"], R["headline"], R["runs"], R["comparator"]
    ops = R["operating_points"]
    rt = ops[ops["policy"] == "recall_target"].set_index("method")
    rows = []
    for n in [PRIMARY] + [m for m in runs if m != PRIMARY]:
        r = rt.loc[n]
        mark = " (comparator)" if n == comp else ""
        rows.append([
            _name(n) + mark,
            f"{_f(r['test_recall'])} ({_ci(r['test_recall_lo'], r['test_recall_hi'])})",
            f"{_f(100 * r['test_fa_per_engine'], 1)} ({_ci(100 * r['test_fa_lo'], 100 * r['test_fa_hi'], 1)})",
            f"{_f(r['test_median_warning'], 0)} ({_ci(r['test_warn_lo'], r['test_warn_hi'], 0)})",
            f"{_f(r['val_recall'])} / {_f(100 * r['val_fa_per_engine'], 1)}",
        ])
    t1 = md_table(rows, ["Method", "Test recall (95% CI)", "Test false alerts per 100 engines (95% CI)", "Median warning cycles (95% CI)", "Validation recall / false alerts per 100"])
    sc = _scorecard(R)
    return (
        f"Test engines: {h['engines']} of {len(R['split_table'])}, held out whole. In the primary experiment below they were not used to fit anything or choose a threshold: "
        f"alert thresholds were chosen on validation engines for {cfg.recall_target:.0%} recall. (Some exploratory tables in the report do select on test; each says so.)\n\n{t1}\n\n{sc}\n\n{_headline_lines(R)}"
    )


def _headline_lines(R: dict) -> str:
    """Absolute difference first, both cost views, break-even; the ratio is secondary and conditional."""
    cfg, h = R["cfg"], R["headline"]
    be = h["breakeven_miss_cost"]
    be_txt = (f"the model is cheaper only if a missed failure costs less than {_f(be, 2)} false-alert units" if np.isfinite(be)
              else "no break-even miss cost exists (the model does not trade extra misses for fewer false alerts)")
    return (
        f"- **Absolute difference (primary statistic):** {h['model_false_alerts']} vs {h['comp_false_alerts']} false alerts, {_f(h['fa_diff_per_100'], 1)} per 100 engines (95% CI {_ci(h['fa_diff_lo'], h['fa_diff_hi'], 1)}); "
        f"caught {h['model_caught']} vs {h['comp_caught']} of {h['model_caught'] + h['model_missed']} failures ({h['model_missed']} vs {h['comp_missed']} missed).\n"
        f"- **Relative reduction (secondary, conditional):** the interval above is computed only over bootstrap resamples where the comparator raised at least one false alert; "
        f"in {h['resamples_comparator_zero']} of {h['resamples']} resamples it raised none and the ratio is undefined there. Ratios from this few events are unstable.\n"
        f"- **Cost at the headline points (recall-target thresholds, r = {cfg.cost_ratio:g}):** total {h['model_cost_total']} vs {h['comp_cost_total']} units, "
        f"{_f(h['model_cost_at_headline'])} vs {_f(h['comp_cost_at_headline'])} per engine; {be_txt}.\n"
        f"- **Cost with cost-minimising thresholds (r = {cfg.cost_ratio:g}):** {_f(h['model_cost'])} vs {_f(h['comp_cost'])} per engine.\n"
        f"- Costs are an abstract model: a miss costs {cfg.cost_ratio:g} false-alert units, inspection is assumed perfect, preventive maintenance is free (sensitivity in the report)."
    )


def _scorecard(R: dict) -> str:
    cfg, h = R["cfg"], R["headline"]
    cal = R["calibration"]
    c = cal[(cal["method"] == PRIMARY) & (cal["split"] == "test") & (cal["probabilities"] == "platt_on_validation")].iloc[0]
    s4 = bool(c["ece"] <= cfg.ece_target)
    yes = lambda b: "**Met**" if b else "**Missed**"  # noqa: E731
    reduction_txt = (
        f"{_pct(h['reduction'])} (95% CI {_ci(h['reduction_lo'], h['reduction_hi'], 0, True)}); "
        f"{h['model_false_alerts']} vs {h['comp_false_alerts']} false alerts in {h['engines']} engines; "
        f"test recall {_f(h['model_recall'])} vs {_f(h['comp_recall'])}"
        if np.isfinite(h["reduction"]) else f"undefined: the comparator raised no false alerts ({h['model_false_alerts']} vs 0)"
    )
    rows = [
        ["S1", f"False alerts down at least {cfg.target_reduction:.0%} vs comparator ({_name(R['comparator'])}), test recalls within {cfg.recall_tolerance * 100:.0f} points", reduction_txt, yes(h["s1_met"])],
        ["S2", "Lower end of the 95% interval of the reduction above 0 (interval conditional on resamples with a comparator false alert)", f"lower end {_pct(h['reduction_lo'])}", yes(h["s2_met"])],
        ["S3", "Median warning cycles reported with an interval", f"{_f(h['model_median_warning'], 0)} (model) vs {_f(h['comp_median_warning'], 0)} (comparator); difference {_f(h['warn_diff'], 1)} ({_ci(h['warn_diff_lo'], h['warn_diff_hi'], 1)})", "Reported"],
        ["S4", f"Test ECE of the calibrated boosting probabilities at most {cfg.ece_target}", f"{_f(c['ece'], 3)} (95% CI {_ci(c['ece_lo'], c['ece_hi'], 3)})", yes(s4)],
        ["S5", f"Lower mean test cost than the comparator at r = {cfg.cost_ratio:g}, each at its validation cost-minimising threshold (point estimate)", f"{_f(h['model_cost'])} vs {_f(h['comp_cost'])} per engine (recall {_f(h['model_cost_recall'])} vs {_f(h['comp_cost_recall'])}); difference {_f(h['cost_diff'])} ({_ci(h['cost_diff_lo'], h['cost_diff_hi'])})", yes(h["s5_met"])],
    ]
    t = md_table(rows, ["#", "Pre-declared criterion", "Result on test engines", "Verdict"], ["l", "l", "l", "l"])
    sup = [
        ["S2, original run convention (clipped ratios, undefined scored 0 / -1)", f"lower end {_pct(h['reduction_orig_lo'])}", yes(h["s2_met_original_convention"])],
        ["S2, stricter reading used in the first write-up (S2 and S1)", "", yes(h["s2_strict"])],
        ["S5, stricter reading used in the first write-up (whole interval below 0)", f"interval {_ci(h['cost_diff_lo'], h['cost_diff_hi'])}", yes(h["s5_strict"])],
    ]
    return t + "\n\nSupplementary readings, not the declared criteria:\n\n" + md_table(sup, ["Reading", "Result", "Verdict"], ["l", "l", "l"])


# ---------------------------------------------------------------- full report
def report_md(R: dict, changes: str) -> str:
    cfg, h, runs, comp = R["cfg"], R["headline"], R["runs"], R["comparator"]
    out = [f"# Evaluation report\n\nGenerated by `python run.py`. Mode: {R['mode']}. Every number below comes from that run.\n"]
    out.append("## 1. Setup\n")
    split = R["split_table"]["split"].value_counts()
    out.append(
        f"- Data: NASA C-MAPSS FD001 to FD004 training files, {len(R['split_table'])} run-to-failure engines "
        f"(`data/PROVENANCE.md`). Split by engine: {split.get('train', 0)} train, {split.get('val', 0)} validation, {split.get('test', 0)} test, stratified by subset, seed {cfg.split_seed}.\n"
        f"- Alert definition: horizon {cfg.horizon} cycles, minimum useful lead {cfg.min_lead}, lockout {cfg.lockout} after a false alert. "
        f"Recall target {cfg.recall_target:.0%}; cost of a missed failure {cfg.cost_ratio:g} false-alert units (an assumption).\n"
        f"- Sensors kept after training-set screening: {', '.join(R['sensors'])} ({len(R['sensors'])} of 21).\n"
        f"- Comparator for the headline (fewest validation false alerts among rule baselines at the recall target): **{_name(comp)}**.\n"
        f"- Bootstrap: {cfg.n_boot} resamples of test engines, paired across methods, percentile intervals.\n"
    )
    out.append("## 2. Success criteria, as declared before any model was fitted\n\n" + _scorecard(R) + "\n")
    if not np.isfinite(h["reduction"]):
        out.append("The comparator raised no test false alerts, so the relative reduction is undefined; S1 is therefore not met.\n")
    out.append(
        f"Reading S1: the model raised {h['model_false_alerts']} false alerts ({_f(h['model_fa_per_100'], 1)} per 100 engines) and the comparator {h['comp_false_alerts']} "
        f"({_f(h['comp_fa_per_100'], 1)} per 100). The difference is {_f(h['fa_diff_per_100'], 1)} per 100 engines (95% CI {_ci(h['fa_diff_lo'], h['fa_diff_hi'], 1)}). "
        f"Test recall differs by {_f(100 * h['recall_gap'], 1)} points (95% CI {_ci(100 * h['recall_gap_lo'], 100 * h['recall_gap_hi'], 1)}). "
        f"In {h['resamples_comparator_zero']} of {h['resamples']} bootstrap resamples the comparator raised no false alerts and the ratio is undefined; the interval for the reduction is conditional on the other resamples (the earlier clipped version is kept as `reduction_orig_*` in `summary.json`).\n\n" + _headline_lines(R) + "\n"
    )
    out.append("## 3. Operating points at the recall target (thresholds chosen on validation)\n\n" + results_block(R).split("\n\n", 1)[1].split("\n\n")[0] + "\n")
    out.append(_vs_all(R))
    out.append(_floor(R))
    out.append("![False alerts against recall](tradeoff.svg)\n\n![Warning cycles](warning_cycles.svg)\n")
    out.append("## 4. Cost framing\n")
    out.append(_cost(R))
    out.append("## 5. Calibration\n")
    out.append(_calib(R))
    out.append("## 6. Ablations (test, descriptive)\n")
    out.append(_ablation(R))
    out.append("## 7. Sensitivity\n")
    out.append(_sens(R))
    out.append("## 8. Error analysis\n")
    out.append(_errors(R))
    out.append("## 9. Review follow-ups (all added after the test run)\n")
    out.append(_review(R))
    out.append("## 10. Changes after seeing results\n\n" + changes + "\n")
    return "\n".join(out)


def _floor(R: dict) -> str:
    mc = R["matched_curve"]
    rows = []
    for _, r in mc.iterrows():
        if not r["feasible"]:
            rows.append([_name(r["method"]), f"{r['recall_floor']:.2f}", "infeasible", "", "", "", ""])
            continue
        rows.append([_name(r["method"]), f"{r['recall_floor']:.2f}", f"{_f(r['selected_threshold'], 2)}", _f(r["achieved_recall"]), str(int(r["false_alerts"])),
                     f"{_f(r['fa_diff_vs_comparator_per_100'], 1)} ({_ci(r['fa_diff_lo_per_100'], r['fa_diff_hi_per_100'], 1)})", f"{_f(100 * r['recall_diff_vs_comparator'], 1)} points"])
    return ("### Minimum empirical test false alerts subject to a recall floor (exploratory, test-selected)\n\n"
            "For each method and floor, the threshold with the fewest **test** false alerts among thresholds whose **test** recall reaches the floor (ties: highest threshold). "
            "The threshold is chosen on the same engines that are scored, so the false-alert counts are optimistic and the bootstrap interval re-optimises inside each resample. "
            "It is a read-off of the curves, not a matched-recall comparison. Achieved recall and the recall difference against the comparator are shown because they differ from the floor.\n\n"
            + md_table(rows, ["Method", "Recall floor", "Selected log-odds threshold", "Achieved test recall", "Test false alerts", "False alerts per 100 minus comparator (95% CI)", "Recall minus comparator"], ["l", "r", "r", "r", "r", "r", "r"])
            + "\n\nFeasibility across bootstrap resamples (share of resamples where the floor is reachable) is in `recall_floor_test_selected.csv`.\n\n")


def _review(R: dict) -> str:
    cfg, h, comp = R["cfg"], R["headline"], R["comparator"]
    o = []
    # sparse events
    sp = R["sparse"]
    o.append("### 9.1 Sparse events: who raised the false alerts\n")
    o.append(
        f"Model: {sp['model_false_alerts']} false alerts in {sp['model_engines_with_false_alert']} engines (exact Poisson 95% interval {_f(sp['model_fa_per_100_exact_lo'], 1)} to {_f(sp['model_fa_per_100_exact_hi'], 1)} per 100 engines). "
        f"Comparator: {sp['comp_false_alerts']} in {sp['comp_engines_with_false_alert']} engines ({_f(sp['comp_fa_per_100_exact_lo'], 1)} to {_f(sp['comp_fa_per_100_exact_hi'], 1)} per 100). "
        f"Engines with a false alert from both: {sp['engines_with_false_alert_in_both']}. Leaving out one test engine at a time, the absolute difference ranges from {sp['loo_difference_min']} to {sp['loo_difference_max']} alerts "
        f"and the reduction from {_pct(sp['loo_reduction_min'])} to {_pct(sp['loo_reduction_max'])} (most influential engine {sp['loo_worst_engine']}). "
        "A bootstrap cannot create false alerts the model never raised, so resamples with zero model alerts understate its uncertainty. Per-engine counts: `paired_false_alerts_by_engine.csv`.\n")
    # warning
    wp, ws = R["warning_paired"], R["warning_shares"]
    rows = [[_name(r["method"]), str(int(r["caught"])), *[_pct(r[c]) for c in ws.columns[2:]]] for _, r in ws.iterrows()]
    o.append("### 9.2 Warning time on comparable engines\n")
    o.append(f"The headline medians condition on different catch sets ({h['model_caught']} vs {h['comp_caught']} engines). On the {wp['engines_caught_by_both']} engines both caught, the paired median warning difference (model minus comparator) is {_f(wp['paired_median_warning_diff'], 1)} cycles "
             f"(95% CI {_ci(wp['paired_median_warning_diff_lo'], wp['paired_median_warning_diff_hi'], 1)}); {wp['model_only']} engines were caught only by the model and {wp['comp_only']} only by the comparator.\n\n"
             + md_table(rows, ["Method", "Failures caught"] + [str(c).replace("_", " ") for c in ws.columns[2:]]) + "\n\nShares are of all failures (a missed failure counts as no warning); the bootstrap interval resamples engines.\n")
    # cost
    be = h["breakeven_miss_cost"]
    o.append("### 9.3 Cost: both policies, break-even and sensitivity\n")
    o.append(f"At the recall-target headline points the model costs {h['model_cost_total']} vs {h['comp_cost_total']} units in total ({_f(h['model_cost_at_headline'])} vs {_f(h['comp_cost_at_headline'])} per engine at r = {cfg.cost_ratio:g}); "
             f"difference {_f(h['cost_at_headline_diff'])} (95% CI {_ci(h['cost_at_headline_diff_lo'], h['cost_at_headline_diff_hi'])}). Break-even miss cost: {_f(be, 2) if np.isfinite(be) else 'none'}. "
             f"With thresholds that minimise validation cost the two are {_f(h['model_cost'])} vs {_f(h['comp_cost'])} per engine (difference {_f(h['cost_diff'])}, CI {_ci(h['cost_diff_lo'], h['cost_diff_hi'])}).\n\n")
    d = R["cost_policy_rule"]
    rows = [[f"{r['cost_ratio']:g}", _name(r["rule_chosen_on_validation"]), _f(r["model_cost"]), _f(r["rule_cost"]), f"{_f(r['difference'])} ({_ci(r['diff_lo'], r['diff_hi'])})"] for _, r in d.iterrows()]
    o.append("Secondary comparison: at each r the rule baseline is the one with the lowest validation cost at that r (the declared S5 keeps the recall-target comparator).\n\n"
             + md_table(rows, ["r", "Rule chosen on validation", "Model cost", "Rule cost", "Difference (95% CI)"]) + "\n")
    d = R["cost_scenarios"]
    rows = [[r["policy"].replace("_", " "), f"{r['planned_repair_cost']:g}", f"{r['inspection_accuracy']:g}", f"{r['life_cost_per_cycle']:g}", _f(r["model_cost_per_engine"]), _f(r["comparator_cost_per_engine"]), _f(r["difference"])] for _, r in d.iterrows()]
    o.append("The cost model is abstract and assumes perfect inspection. Sensitivity to the cost of planned repair on a catch, to inspection accuracy, and to lost life per cycle of early warning (false-alert units), one factor at a time:\n\n"
             + md_table(rows, ["Policy", "Planned repair cost", "Inspection accuracy", "Lost life per cycle", "Model cost / engine", "Comparator cost / engine", "Difference"]) + "\n")
    # grid
    g = R["grid_resolution"]
    rows = [[_name(r["method"]), r["grid"], str(int(r["thresholds"])), _f(r["val_recall"], 3), _f(100 * r["val_false_alerts_per_engine"], 2), "yes" if r["target_met"] else "no", _f(r["val_cost_at_cost_choice"], 3)] for _, r in g.iterrows()]
    ex = R["exact"]
    eh = ex["headline"]
    o.append("### 9.4 Threshold-grid resolution (validation only) and the exact-threshold amendment\n")
    o.append("Thresholds were searched on 300 score quantiles. The table compares grid sizes on validation engines only (recall target policy and cost policy).\n\n"
             + md_table(rows, ["Method", "Grid", "Thresholds", "Validation recall at target choice", "Validation false alerts per 100", "Target met", "Validation cost at cost choice"]) + "\n")
    o.append(f"Post-test amendment, reported next to the original: rerunning the rules and the primary model with every distinct validation score as a candidate threshold gives comparator {_name(ex['comparator'])}, "
             f"{eh['model_false_alerts']} vs {eh['comp_false_alerts']} test false alerts, caught {eh['model_caught']} vs {eh['comp_caught']} (as run: {h['model_caught']} vs {h['comp_caught']}), recall {_f(eh['model_recall'])} vs {_f(eh['comp_recall'])}, S1 {'met' if eh['s1_met'] else 'missed'}. "
             f"Selected recall-target thresholds identical to the original grid for: {', '.join(k for k, v in ex['same_choice'].items() if v) or 'none'}; the others moved slightly (the table above shows the validation false alerts at the target did not change for any method). The original 300-quantile result stays the primary result.\n")
    # supplementary models
    sh = R["supp_headline"]
    rows = [[_name(r["candidate"]), _name(r["against"]), f"{r['model_false_alerts']} vs {r['comp_false_alerts']}", f"{r['model_caught']} vs {r['comp_caught']}", _f(r["fa_diff_per_100"], 1) + f" ({_ci(r['fa_diff_lo'], r['fa_diff_hi'], 1)})", "yes" if r["s1_met"] else "no"] for _, r in sh.iterrows()]
    ti = R["tuned_info"]
    o.append("### 9.5 Supplementary models (added after the test run; nothing is selected on them)\n")
    o.append(f"**Tuned rule baseline:** a composite rule whose sensors, smoothing window and persistence were selected by engine-grouped 5-fold cross-validation on training engines over a small pre-specified grid (grid size {ti['grid_size']}); "
             f"chosen sensors {', '.join(ti['sensors'])}, window {ti['window']}, persistence {ti['persistence']}. The threshold is set on validation like every method. "
             "**Actionable-label model:** the boosting model trained only on rows with RUL at least the minimum useful lead, so the label no longer includes the 0 to 9 cycles that cannot count as a catch.\n\n"
             + md_table(rows, ["Candidate", "Against", "Test false alerts (candidate vs other)", "Caught", "False alerts per 100 minus other (95% CI)", "S1"]) + "\n")
    # calibration
    c = R["calibration_detail"]
    rows = [[_name(r["method"]), r["scope"], r["weighting"], _f(r["ece"], 3), str(int(r["effective_bins"])), _f(r["brier"], 4), _f(r["log_loss"], 3), _f(r["slope"], 2), str(int(r["rows"])), str(int(r["engines"]))] for _, r in c[c["method"].isin([PRIMARY, "gbm_rolling_actionable"])].iterrows()]
    o.append("### 9.6 Calibration detail\n")
    o.append("ECE is pooled over every cycle, including cycles after an engine would already have been serviced, so it is not the calibration of the probabilities an operator would act on. "
             "The table recomputes it on other row sets (actionable rows, in-service rows, rows near the alert threshold) and weights engines equally; effective bins can be fewer than 10 when scores tie. "
             "Calibration slope is the logistic slope of the outcome on the log-odds (1 is ideal). Platt coefficients are checked for sign: "
             f"smallest fitted coefficient {_f(R['platt_min_coef'], 3)}. All methods and subsets: `calibration_detail.csv`, `calibration_by_subset.csv`.\n\n"
             + md_table(rows, ["Method", "Scope", "Weighting", "ECE", "Effective bins", "Brier", "Log loss", "Slope", "Rows", "Engines"]) + "\n")
    # nonmonotone + missed
    nm = R["nonmonotone"]
    o.append("### 9.7 Recall is not guaranteed monotone in the threshold\n")
    o.append("Because a false alert starts a lockout, lowering the threshold can turn a catch into a miss (a unit test builds such a trace), so recall need not fall monotonically as the threshold rises. "
             "Number of neighbouring-threshold pairs on the validation curves where recall rises with the threshold: " + "; ".join(f"{_name(r['method'])} {int(r['pairs_where_recall_rises'])} of {int(r['pairs'])}" for _, r in nm.iterrows()) + ". "
             "On these curves the effect did not occur.\n")
    m = R["missed"]
    if len(m):
        cnt = m.groupby(["method", "outcome"]).size().reset_index(name="engines")
        o.append("### 9.8 Missed failures by cause\n")
        o.append(md_table([[_name(r.method), r.outcome, str(r.engines)] for r in cnt.itertuples()], ["Method", "Outcome", "Engines"], ["l", "l", "r"]) + "\n")
    # resplits
    d = R["resplits"]
    o.append("### 9.9 Repeated holdouts\n")
    o.append(f"The {len(d)} other splits are overlapping repeated holdouts of the model-versus-rule comparison (the same 709 engines are re-divided; they are not independent, and the whole pipeline is not repeated for every analysis). "
             f"Comparator identity: {', '.join(f'{_name(k)} x{v}' for k, v in d['comparator'].value_counts().items())}. Splits where the comparator raised no false alerts: {int(d['comparator_zero_false_alerts'].sum())}. "
             f"Recall gap (model minus comparator): median {_f(100 * (d['model_recall'] - d['comp_recall']).median(), 1)} points, range {_f(100 * (d['model_recall'] - d['comp_recall']).min(), 1)} to {_f(100 * (d['model_recall'] - d['comp_recall']).max(), 1)}; "
             f"S1 met in {int(d['s1_met'].sum())} of {len(d)} (recalls matched within the tolerance in {int(d['matched'].sum())}). Smallest fitted Platt coefficient across splits {_f(d['platt_coef'].min(), 3)}. Per-split rows: `resplits.csv`.\n")
    return "\n".join(o)


def _vs_all(R: dict) -> str:
    rows = []
    for _, r in R["vs_all"].iterrows():
        rows.append([_name(r["baseline"]), f"{_f(r['comp_fa_per_100'], 1)}", f"{_f(r['comp_recall'])}", _pct(r["reduction"]) if np.isfinite(r["reduction"]) else "n/a", _ci(r["reduction_lo"], r["reduction_hi"], 0, True), _f(r["fa_diff_per_100"], 1) + f" ({_ci(r['fa_diff_lo'], r['fa_diff_hi'], 1)})"])
    return "### Rolling-feature boosting against every other method\n\n" + md_table(rows, ["Baseline", "Its false alerts per 100", "Its test recall", "Reduction", "95% CI of reduction", "Difference per 100 engines (95% CI)"]) + "\n"


def _cost(R: dict) -> str:
    d = R["cost_sweep"]
    rows = []
    for n in R["runs"]:
        x = d[d["method"] == n].set_index("ratio")
        rows.append([_name(n)] + [f"{_f(x.loc[r, 'cost'])} ({_ci(x.loc[r, 'cost_lo'], x.loc[r, 'cost_hi'])})" for r in R["cfg"].cost_ratios])
    rows.append(["Never alert"] + [f"{r:g}" for r in R["cfg"].cost_ratios])
    txt = "Mean test cost per engine (false-alert units; a miss costs r units, a false alert 1, a catch 0). Each method's threshold minimises validation cost at that r.\n\n"
    txt += md_table(rows, ["Method"] + [f"r = {r:g}" for r in R["cfg"].cost_ratios]) + "\n\n![Cost against r](cost.svg)\n"
    return txt


def _calib(R: dict) -> str:
    c = R["calibration"]
    c = c[c["split"] == "test"]
    rows = []
    for _, r in c.iterrows():
        rows.append([_name(r["method"]), r["probabilities"].replace("_", " "), f"{_f(r['ece'], 3)} ({_ci(r['ece_lo'], r['ece_hi'], 3)})", f"{_f(r['brier'], 4)} ({_ci(r['brier_lo'], r['brier_hi'], 4)})", f"{_f(r['log_loss'], 3)}"])
    a = R["row_auc"].set_index("method")
    return (
        "Row-level probability that the engine fails within the horizon, test rows. ECE uses up to 10 equal-frequency bins fixed on the test rows (the bootstrap does not re-bin). "
        "The percentile bootstrap interval for ECE sits above the point estimate because ECE is biased upward under resampling; read it as a rough width, not a symmetric interval.\n\n"
        + md_table(rows, ["Method", "Probabilities", "ECE (95% CI)", "Brier (95% CI)", "Log loss"])
        + f"\n\nRow-level ROC AUC on test: boosting on rolling features {_f(a.loc[PRIMARY, 'test_auc'], 3)}, logistic regression on rolling features {_f(a.loc['logreg_rolling', 'test_auc'], 3)}, "
        f"boosting on current cycle {_f(a.loc['gbm_current', 'test_auc'], 3)}.\n\n![Reliability](calibration.svg)\n"
    )


def _ablation(R: dict) -> str:
    rows = []
    for _, r in R["ablation"].iterrows():
        rows.append([r["variant"].replace("_", " "), str(r["n_features"]), _f(r["test_recall"]), _f(r["test_fa_per_100"], 1), f"{_f(r['fa_per_100_minus_full'], 1)} ({_ci(r['fa_diff_lo'], r['fa_diff_hi'], 1)})", f"{_f(100 * r['recall_minus_full'], 1)} ({_ci(100 * r['recall_diff_lo'], 100 * r['recall_diff_hi'], 1)})", _f(r["test_median_warning"], 0), _f(r["test_auc"], 3)])
    imp = R["importance"]
    return (
        "Each variant is refitted, recalibrated and given its own validation-chosen threshold at the recall target. Differences are paired against the full model, in false alerts per 100 engines and in recall points.\n\n"
        + md_table(rows, ["Variant", "Features", "Test recall", "False alerts per 100", "Difference in false alerts per 100 (95% CI)", "Difference in recall points (95% CI)", "Median warning", "Row AUC"])
        + "\n\nPermutation importance of feature groups for the full model, drop in validation ROC AUC "
        + f"(base {_f(R['importance_base_auc'], 3)}): "
        + "; ".join(f"{r.feature_group} {_f(r.val_auc_drop, 4)}" for r in imp.itertuples())
        + ".\n"
    )


def _sens(R: dict) -> str:
    rows = []
    for _, r in R["sensitivity"].iterrows():
        rows.append([r["setting"], _name(r["comparator"]), f"{_f(r['model_fa_per_100'], 1)} / {_f(r['comp_fa_per_100'], 1)}", f"{_f(r['model_recall'])} / {_f(r['comp_recall'])}", _pct(r["reduction"]) if np.isfinite(r["reduction"]) else "n/a", _ci(r["reduction_lo"], r["reduction_hi"], 0, True), "yes" if r["s1_met"] else "no"])
    t = "### Alert definition\n\nAll choices (sensor picks, models, thresholds, comparator) are redone on validation for every row.\n\n"
    t += md_table(rows, ["Setting", "Comparator", "False alerts per 100: model / comparator", "Test recall: model / comparator", "Reduction", "95% CI", "S1"], ["l", "l", "r", "r", "r", "r", "l"])
    rows = []
    for _, r in R["recall_sweep"].iterrows():
        rows.append([f"{r['recall_target']:.2f}", _name(r["comparator"]), f"{_f(r['model_fa_per_100'], 1)} / {_f(r['comp_fa_per_100'], 1)}", f"{_f(r['model_recall'])} / {_f(r['comp_recall'])}", _pct(r["reduction"]) if np.isfinite(r["reduction"]) else "n/a", _ci(r["reduction_lo"], r["reduction_hi"], 0, True)])
    t += "\n\n### Recall target\n\n" + md_table(rows, ["Validation recall target", "Comparator", "False alerts per 100: model / comparator", "Test recall: model / comparator", "Reduction", "95% CI"], ["l", "l", "r", "r", "r", "r"])
    rows = []
    for _, r in R["tie_break"].iterrows():
        rows.append(["highest threshold (primary; chosen during development, not declared in advance)" if r["tie_break"] == "high" else "lowest threshold (added after the test run)", _name(r["comparator"]),
                     f"{_f(r['model_val_recall'])} / {_f(r['comp_val_recall'])}", f"{_f(r['model_fa_per_100'], 1)} / {_f(r['comp_fa_per_100'], 1)}",
                     f"{_f(r['model_recall'])} / {_f(r['comp_recall'])}", _pct(r["reduction"]) if np.isfinite(r["reduction"]) else "n/a", _ci(r["reduction_lo"], r["reduction_hi"], 0, True), "yes" if r["s1_met"] else "no"])
    t += ("\n\n### Tie-break when several thresholds have the same fewest validation false alerts (exploratory, added after the test run)\n\n"
          "Several thresholds often tie at zero validation false alerts. The primary rule takes the highest of them, which sits exactly at the recall target. The variant takes the lowest, which keeps more recall. Same fitted models and the same test outcomes; only the threshold choice differs.\n\n"
          + md_table(rows, ["Tie-break", "Comparator", "Validation recall: model / comparator", "Test false alerts per 100: model / comparator", "Test recall: model / comparator", "Reduction", "95% CI", "S1"], ["l", "l", "r", "r", "r", "r", "r", "l"]))
    d = R["resplits"]
    ok = d["reduction"].dropna()
    t += (
        f"\n\n### Other random engine splits\n\nOverlapping repeated holdouts of the model-versus-comparator comparison on {len(d)} other splits (seeds 1000 to {1000 + len(d) - 1}); not independent. Descriptive only; the primary split is unchanged.\n\n"
        f"- Model false alerts per 100 test engines: median {_f(d['model_fa_per_100'].median(), 1)}, range {_f(d['model_fa_per_100'].min(), 1)} to {_f(d['model_fa_per_100'].max(), 1)}.\n"
        f"- Comparator false alerts per 100: median {_f(d['comp_fa_per_100'].median(), 1)}, range {_f(d['comp_fa_per_100'].min(), 1)} to {_f(d['comp_fa_per_100'].max(), 1)}.\n"
        f"- Reduction defined in {len(ok)} of {len(d)} splits (undefined when the comparator raised no false alerts); median {_pct(ok.median()) if len(ok) else 'n/a'}.\n"
        f"- S1 met (reduction ≥ {R['cfg'].target_reduction:.0%} with test recalls within {R['cfg'].recall_tolerance * 100:.0f} points) in {int(d['s1_met'].sum())} of {len(d)} splits; recalls not matched in {int((~d['matched']).sum())}.\n"
        f"- Model test recall: median {_f(d['model_recall'].median())}, range {_f(d['model_recall'].min())} to {_f(d['model_recall'].max())}.\n\n![Other splits](resplits.svg)\n"
    )
    return t


def _errors(R: dict) -> str:
    comp = R["comparator"]
    s = R["by_subset"]
    rows = []
    for n in s["method"].unique():
        for _, r in s[s["method"] == n].iterrows():
            rows.append([_name(n), r["group"], str(r["engines"]), _f(r["recall"]), _f(100 * r["fa_per_engine"], 1), _f(r["median_warning"], 0)])
    t = "### By C-MAPSS subset (test engines)\n\n" + md_table(rows, ["Method", "Subset", "Engines", "Recall", "False alerts per 100", "Median warning"], ["l", "l", "r", "r", "r", "r"])
    s = R["by_life"]
    rows = []
    for n in s["method"].unique():
        for _, r in s[s["method"] == n].iterrows():
            rows.append([_name(n), r["group"], str(r["engines"]), _f(r["recall"]), _f(100 * r["fa_per_engine"], 1), _f(r["median_warning"], 0)])
    t += "\n\n### By engine life (terciles of test engines' lives)\n\n" + md_table(rows, ["Method", "Life", "Engines", "Recall", "False alerts per 100", "Median warning"], ["l", "l", "r", "r", "r", "r"])
    ev = R["events"]
    fa = ev[ev["kind"] == "false"]
    rows = []
    for n in (PRIMARY, comp):
        x = fa[fa["method"] == n]["rul"]
        rows.append([_name(n), str(len(x)), _f(x.median(), 0) if len(x) else "n/a", _f(x.min(), 0) if len(x) else "n/a"])
    t += "\n\n### False alert timing\n\nRUL at the moment of each false alert (the horizon is " + str(R["cfg"].horizon) + ").\n\n" + md_table(rows, ["Method", "False alerts", "Median RUL at alert", "Smallest RUL at alert"])
    m = R["missed"]
    t += "\n\n### Missed failures at the recall-target thresholds\n\n"
    if len(m):
        rows = [[_name(r.method), r.engine, r.subset, str(r.life_cycles), r.outcome] for r in m.itertuples()]
        t += md_table(rows, ["Method", "Engine", "Subset", "Life (cycles)", "Outcome"], ["l", "l", "l", "r", "l"])
        t += "\n\n'late only' means every alert came with fewer than the minimum useful lead; 'never alerted' means the score never reached the threshold; 'false alerts only' and 'false alerts, then late' include an earlier false alert.\n"
    else:
        t += "None.\n"
    t += "\n![Example score traces](traces.svg)\n"
    return t


# ---------------------------------------------------------------- files
def _csv(df: pd.DataFrame, path: Path) -> None:
    df.round(ROUND).to_csv(path, index=False, lineterminator="\n")


def manifest() -> dict:
    h = {n: hashlib.sha256((ROOT / "predmaint" / n).read_bytes()).hexdigest() for n in SOURCE_FILES}
    data = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "data" / "raw").glob("*"))}
    libs = {k: version(k) for k in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib")}
    return {"source_sha256": h, "data_sha256": data, "libraries": libs}


def _round_json(x, nd: int = 6):
    """Round floats so that last-bit differences between CPUs cannot change a committed JSON file."""
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round_json(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round_json(v, nd) for v in x]
    return x


def summary_json(R: dict) -> dict:
    h = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in R["headline"].items()}
    cal = R["calibration"]
    c = cal[(cal["method"] == PRIMARY) & (cal["split"] == "test") & (cal["probabilities"] == "platt_on_validation")].iloc[0]
    return {"mode": R["mode"], "comparator": R["comparator"], "headline": h, "ece_gbm_rolling_test": float(c["ece"]), "sensors": R["sensors"],
            "sparse_events": R["sparse"], "warning_paired": R["warning_paired"], "exact_threshold_amendment": {k: v for k, v in R["exact"]["headline"].items()} | {"comparator": R["exact"]["comparator"]},
            "tuned_rule": {k: v for k, v in R["tuned_info"].items()}, "platt_min_coef": R["platt_min_coef"],
            "test_engines": int(R["headline"]["engines"])}


def build(out: Path, changes: str = "", mode: str = "full", readme: bool = False) -> dict:
    """Compute everything and write it under `out` (evaluation/ goes under out/evaluation)."""
    R = compute_all(mode)
    ev = Path(out) / "evaluation"
    ev.mkdir(parents=True, exist_ok=True)
    for stale in ev.glob("*"):
        if stale.is_file():
            stale.unlink()
    tables = {
        "operating_points.csv": R["operating_points"], "headline_vs_all_methods.csv": R["vs_all"], "recall_floor_test_selected.csv": R["matched_curve"],
        "recall_target_sensitivity.csv": R["recall_sweep"], "cost_sweep.csv": R["cost_sweep"], "calibration.csv": R["calibration"],
        "calibration_bins.csv": R["calibration_bins"], "row_auc.csv": R["row_auc"], "ablation.csv": R["ablation"], "importance.csv": R["importance"],
        "setting_sensitivity.csv": R["sensitivity"], "tie_break_sensitivity.csv": R["tie_break"], "resplits.csv": R["resplits"], "error_by_subset.csv": R["by_subset"], "error_by_life.csv": R["by_life"],
        "alert_events_test.csv": R["events"], "missed_failures.csv": R["missed"], "engine_split.csv": R["split_table"],
        "paired_false_alerts_by_engine.csv": R["paired_fa"], "warning_shares.csv": R["warning_shares"], "cost_scenarios.csv": R["cost_scenarios"],
        "cost_policy_rule_comparison.csv": R["cost_policy_rule"], "threshold_grid_resolution.csv": R["grid_resolution"], "recall_nonmonotone.csv": R["nonmonotone"],
        "supplementary_operating_points.csv": R["supp_ops"], "supplementary_headline.csv": R["supp_headline"],
        "calibration_detail.csv": R["calibration_detail"], "calibration_by_subset.csv": R["calibration_subset"],
    }
    for name, df in tables.items():
        _csv(df, ev / name)
    # full threshold curves on test, for anyone who wants to redraw the trade-off
    curves = []
    for n, r in R["runs"].items():
        o = r.test
        curves.append(pd.DataFrame({"method": n, "threshold": o.thresholds, "recall": o.recall(), "false_alerts_per_engine": o.fa_per_engine(), "val_recall": r.val.recall(), "val_false_alerts_per_engine": r.val.fa_per_engine()}))
    _csv(pd.concat(curves, ignore_index=True), ev / "threshold_curves.csv")
    frozen = {n: {"recall_target_threshold": r.recall_choice.threshold, "target_met_on_validation": r.recall_choice.target_met,
                  "cost_thresholds": {f"{k:g}": c.threshold for k, c in r.cost_choices.items()}, "info": {k: v for k, v in r.scorer.info.items()}} for n, r in R["runs"].items()}
    (ev / "frozen_thresholds.json").write_text(json.dumps(_round_json(frozen), indent=1, sort_keys=True, default=float) + "\n")
    (ev / "summary.json").write_text(json.dumps(_round_json(summary_json(R)), indent=1, sort_keys=True, default=float) + "\n")
    (ev / "results_block.md").write_text(results_block(R) + "\n")
    (ev / "report.md").write_text(report_md(R, changes))
    charts.write_all(R, ev)
    (ev / "manifest.json").write_text(json.dumps(manifest(), indent=1, sort_keys=True) + "\n")
    if readme:
        update_readme(Path(out) / "docs" / "FULL_REPORT.md", results_block(R))
    return R


def update_readme(path: Path, block: str) -> None:
    text = path.read_text()
    a, b = text.index(README_START) + len(README_START), text.index(README_END)
    path.write_text(text[:a] + "\n" + block + "\n" + text[b:])
