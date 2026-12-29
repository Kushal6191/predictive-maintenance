"""The README quotes numbers. Check every one against the committed outputs so none can drift."""

import ast
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "evaluation"
README = (ROOT / "docs" / "FULL_REPORT.md").read_text()


def f(x, d):
    return f"{x:.{d}f}"


def pct(x):
    return f"{100 * x:.0f}%"


@pytest.fixture(scope="module")
def S():
    return json.loads((EV / "summary.json").read_text())


def has(*needles):
    for n in needles:
        assert n in README, n


def test_headline_numbers(S):
    h = S["headline"]
    has(
        f"{h['model_false_alerts']} false alerts ({f(h['model_fa_per_100'], 1)} per 100 engines)",
        f"the composite rule {h['comp_false_alerts']} ({f(h['comp_fa_per_100'], 1)} per 100)",
        f"the relative reduction is {pct(h['reduction'])} with a conditional 95% interval of {pct(h['reduction_lo'])} to {pct(h['reduction_hi'])}",
        f"{f(h['fa_diff_per_100'], 1)} per 100 engines (95% CI {f(h['fa_diff_lo'], 1)} to {f(h['fa_diff_hi'], 1)})",
        f"{h['model_missed']} failures against {h['comp_missed']}",
        f"{int(h['model_cost_total'])} against {int(h['comp_cost_total'])} units ({f(h['model_cost_at_headline'], 2)} against {f(h['comp_cost_at_headline'], 2)} per engine)",
        f"less than {f(h['breakeven_miss_cost'], 2)} false-alert units",
        f"in {h['resamples_comparator_zero']} of {h['resamples']} bootstrap resamples",
        f"{f(h['model_recall'], 3)} and {f(h['comp_recall'], 3)}",
        f"a gap of {f(-100 * h['recall_gap'], 1)} points (interval {f(-100 * h['recall_gap_hi'], 1)} to {f(-100 * h['recall_gap_lo'], 1)} points)",
        f"raised {h['model_false_alerts']} false alerts and caught {h['model_caught']} failures; the composite health-index rule raised {h['comp_false_alerts']} and caught {h['comp_caught']}",
        f"{f(h['model_median_warning'], 0)} cycles for the model and {f(h['comp_median_warning'], 0)} for the composite rule (difference {f(h['warn_diff'], 1)}, interval {f(h['warn_diff_lo'], 1)} to {f(h['warn_diff_hi'], 1)})",
        f"boosting probabilities on pooled test rows is {f(S['ece_gbm_rolling_test'], 3)}",
        f"cost {f(h['model_cost'], 2)} per engine against {f(h['comp_cost'], 2)}",
        f"(difference {f(h['cost_diff'], 2)}, interval {f(h['cost_diff_lo'], 2)} to {f(h['cost_diff_hi'], 2)})",
    )
    assert not h["s1_met"] and not h["s2_met"] and not h["s5_met"]  # the README says these were missed
    assert S["comparator"] == "composite_rule"


def test_vs_other_methods():
    v = pd.read_csv(EV / "headline_vs_all_methods.csv").set_index("baseline")
    ops = pd.read_csv(EV / "operating_points.csv")
    rt = ops[ops["policy"] == "recall_target"].set_index("method")
    for name, label in (("age_rule", "age rule"), ("sensor_rule", "best single sensor"), ("smoothed_sensor_rule", "smoothed best sensor"), ("logreg_current", "logistic regression on current readings")):
        has(f"{label} {f(100 * rt.loc[name, 'test_fa_per_engine'], 1)}")
    for name in ("sensor_rule", "smoothed_sensor_rule", "logreg_current"):
        r = v.loc[name]
        has(f"{pct(r['reduction'])}, {pct(r['reduction_lo'])} to {pct(r['reduction_hi'])}")
    lr, gc = rt.loc["logreg_rolling"], rt.loc["gbm_current"]
    has(f"{lr['test_false_alerts']} false alerts at recall {f(lr['test_recall'], 3)}", f"{gc['test_false_alerts']} at {f(gc['test_recall'], 3)}")
    has(f"median {f(rt.loc['age_rule', 'test_median_warning'], 0)}")


def test_test_selected_read_off():
    m = pd.read_csv(EV / "recall_floor_test_selected.csv")
    get = lambda n: m[(m["method"] == n) & (m["recall_floor"] == 0.9)].iloc[0]  # noqa: E731
    g, c, s = get("gbm_rolling"), get("composite_rule"), get("sensor_rule")
    has(f"{int(g['false_alerts'])} false alerts at recall {f(g['achieved_recall'], 3)} for the model, {int(c['false_alerts'])} at {f(c['achieved_recall'], 3)} for the composite rule and {int(s['false_alerts'])} at {f(s['achieved_recall'], 3)} for the best single sensor")
    assert "test-selected" in README or "test* recall floor" in README


def test_post_test_numbers(S):
    ex = S["exact_threshold_amendment"]
    has(f"{ex['model_false_alerts']} vs {ex['comp_false_alerts']} false alerts but {ex['model_caught']} vs {ex['comp_caught']} caught")
    wp = S["warning_paired"]
    has(f"on the {wp['engines_caught_by_both']} engines both caught the paired median difference is {f(wp['paired_median_warning_diff'], 1)} cycles (interval {f(wp['paired_median_warning_diff_lo'], 1)} to {f(wp['paired_median_warning_diff_hi'], 1)})")
    assert S["platt_min_coef"] > 0


def test_error_analysis_numbers():
    sub = pd.read_csv(EV / "error_by_subset.csv")
    g = sub[sub["method"] == "gbm_rolling"].set_index("group")
    has(f"{f(g.loc['FD001', 'recall'], 2)} on FD001 and FD002", f"{f(g.loc['FD003', 'recall'], 2)} on FD003 and {f(g.loc['FD004', 'recall'], 2)} on FD004")
    assert g.loc["FD001", "recall"] == 1 and g.loc["FD002", "recall"] == 1
    life = pd.read_csv(EV / "error_by_life.csv")
    lg = life[life["method"] == "gbm_rolling"].set_index("group")
    has(f"{f(lg.loc['long', 'recall'], 2)} on the longest-lived third of engines against {f(lg.loc['short', 'recall'], 2)} on the shortest")
    miss = pd.read_csv(EV / "missed_failures.csv")
    m = miss[miss["method"] == "gbm_rolling"]
    assert set(m["subset"]) <= {"FD003", "FD004"}
    n_no, n_late = int((m["outcome"] == "never alerted").sum()), int((m["outcome"] == "late only").sum())
    has(f"All {len(m)} missed failures are in FD003 and FD004", f"{n_no} were never alerted and {n_late} were alerted too late")


def test_ablation_numbers():
    a = pd.read_csv(EV / "ablation.csv").set_index("variant")
    r = a.loc["no_age"]
    has(f"raised test recall by {f(100 * r['recall_minus_full'], 1)} points (interval {f(100 * r['recall_diff_lo'], 1)} to {f(100 * r['recall_diff_hi'], 1)}) at {f(r['test_fa_per_100'], 1)} false alerts per 100 engines")


def test_cost_numbers():
    c = pd.read_csv(EV / "cost_sweep.csv")
    x = c[c["ratio"] == 20].set_index("method")
    has(f"logistic regression on rolling features {f(x.loc['logreg_rolling', 'cost'], 2)}", f"boosting on current readings {f(x.loc['gbm_current', 'cost'], 2)}")


def test_sensitivity_numbers():
    s = pd.read_csv(EV / "setting_sensitivity.csv").set_index("setting")
    r = pd.read_csv(EV / "recall_target_sensitivity.csv").set_index("recall_target")
    has(
        f"at a 95% validation recall target {pct(r.loc[0.95, 'reduction'])} (interval {pct(r.loc[0.95, 'reduction_lo'])} to {pct(r.loc[0.95, 'reduction_hi'])})",
        f"at 98% {pct(r.loc[0.98, 'reduction'])} ({pct(r.loc[0.98, 'reduction_lo'])} to {pct(r.loc[0.98, 'reduction_hi'])})",
    )
    h30, hard = s.loc["H 30"], s.loc["H 100, L_min 30 (added after validation results)"]
    has(f"with horizon 30 {pct(h30['reduction'])} ({pct(h30['reduction_lo'])} to {pct(h30['reduction_hi'])})", f"the model raised none against {f(hard['comp_fa_per_100'], 1)} per 100 engines")
    assert hard["model_fa_per_100"] == 0


def test_resplit_numbers():
    d = pd.read_csv(EV / "resplits.csv")
    has(
        f"median of {f(d['model_fa_per_100'].median(), 1)} false alerts per 100 test engines against {f(d['comp_fa_per_100'].median(), 1)}",
        f"held in {int(d['s1_met'].sum())} of {len(d)}",
        f"ranged from {f(d['model_recall'].min(), 2)} to {f(d['model_recall'].max(), 2)}",
    )


def test_tie_break_sentence():
    t = pd.read_csv(EV / "tie_break_sensitivity.csv").set_index("tie_break")
    lo = t.loc["low"]
    has(f"test recalls {f(lo['model_recall'], 3)} and {f(lo['comp_recall'], 3)}", f"{int(lo['model_false_alerts'])} false alerts against {int(lo['comp_false_alerts'])}")


def test_data_counts_and_honesty_statements():
    sp = pd.read_csv(EV / "engine_split.csv")["split"].value_counts()
    has(f"{sp.sum()} engines", f"{sp['train']} train, {sp['val']} validation, {sp['test']} test")
    has("the pre-declared headline target was missed", "real, public and **simulated**", "Changes after seeing results", "Not tuned.", "Data copy not compared with NASA's server")


def test_changes_section_matches_the_code():
    from predmaint.changes import CHANGES

    assert CHANGES.strip() in README


def test_test_count_in_readme_matches_the_suite():
    n = 0
    for p in (ROOT / "tests").glob("test_*.py"):
        n += sum(isinstance(x, ast.FunctionDef) and x.name.startswith("test_") for x in ast.walk(ast.parse(p.read_text())))
    m = re.search(r"python -m pytest -q\s+# (\d+) tests", README)
    assert m and int(m.group(1)) == n, (m and m.group(1), n)
    assert n >= 30
