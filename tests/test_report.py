import hashlib
import json
import xml.dom.minidom as md
from pathlib import Path

import pandas as pd
import pytest

from predmaint.changes import CHANGES
from predmaint.report import README_END, README_START, SOURCE_FILES, build, manifest

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "evaluation"
EXPECTED = (
    "report.md", "summary.json", "manifest.json", "frozen_thresholds.json", "results_block.md", "operating_points.csv",
    "headline_vs_all_methods.csv", "recall_floor_test_selected.csv", "recall_target_sensitivity.csv", "cost_sweep.csv", "calibration.csv",
    "calibration_bins.csv", "row_auc.csv", "ablation.csv", "importance.csv", "setting_sensitivity.csv", "resplits.csv",
    "error_by_subset.csv", "error_by_life.csv", "alert_events_test.csv", "missed_failures.csv", "engine_split.csv",
    "threshold_curves.csv", "paired_false_alerts_by_engine.csv", "warning_shares.csv", "cost_scenarios.csv", "cost_policy_rule_comparison.csv", "threshold_grid_resolution.csv", "recall_nonmonotone.csv", "supplementary_operating_points.csv", "supplementary_headline.csv", "calibration_detail.csv", "calibration_by_subset.csv", "tradeoff.svg", "warning_cycles.svg", "calibration.svg", "cost.svg", "traces.svg", "resplits.svg",
)


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    a, b = tmp_path_factory.mktemp("a"), tmp_path_factory.mktemp("b")
    build(a, CHANGES, mode="fast")
    build(b, CHANGES, mode="fast")
    return a / "evaluation", b / "evaluation"


def test_two_builds_are_byte_identical(builds):
    a, b = builds
    files = sorted(p.name for p in a.iterdir())
    assert files == sorted(p.name for p in b.iterdir())
    for f in files:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_build_writes_every_expected_output(builds):
    assert set(EXPECTED) <= {p.name for p in builds[0].iterdir()}


def test_svgs_are_well_formed(builds):
    for name in EXPECTED:
        if name.endswith(".svg"):
            md.parseString((builds[0] / name).read_text())


def test_report_carries_the_honesty_labels(builds):
    text = (builds[0] / "report.md").read_text()
    for needle in ("Success criteria, as declared before any model was fitted", "Changes after seeing results", "S1", "S2", "S4", "S5", "descriptive"):
        assert needle in text


def test_fast_build_excludes_the_primary_test_engines(builds):
    primary = json.loads((EV / "summary.json").read_text())
    fast = pd.read_csv(builds[0] / "engine_split.csv")
    committed = pd.read_csv(EV / "engine_split.csv")
    test_engines = set(committed.loc[committed["split"] == "test", "engine"])
    assert not (set(fast["engine"]) & test_engines)
    assert primary["mode"] == "full"


def test_threshold_curves_cover_every_method(builds):
    d = pd.read_csv(builds[0] / "threshold_curves.csv")
    assert d["method"].nunique() == 8 and d["recall"].between(0, 1).all()


# ---- the committed outputs
def test_committed_outputs_exist_and_were_built_in_full_mode():
    for f in EXPECTED:
        assert (EV / f).exists(), f
    assert json.loads((EV / "summary.json").read_text())["mode"] == "full"


def test_committed_outputs_are_not_stale():
    """The manifest holds the hash of every source and data file used. Edit the code or data without
    re-running `python run.py` and this fails."""
    committed = json.loads((EV / "manifest.json").read_text())
    now = manifest()
    assert committed["source_sha256"] == now["source_sha256"], "code changed since the outputs were generated: run python run.py"
    assert committed["data_sha256"] == now["data_sha256"]
    assert committed["libraries"] == now["libraries"], "library versions differ from the ones the outputs were generated with"
    assert sorted(committed["source_sha256"]) == SOURCE_FILES


def test_readme_results_block_is_the_generated_one():
    readme = (ROOT / "docs" / "FULL_REPORT.md").read_text()
    block = readme[readme.index(README_START) + len(README_START) : readme.index(README_END)].strip()
    assert block == (EV / "results_block.md").read_text().strip()


def test_committed_summary_matches_committed_tables():
    s = json.loads((EV / "summary.json").read_text())
    ops = pd.read_csv(EV / "operating_points.csv")
    rt = ops[ops["policy"] == "recall_target"].set_index("method")
    h = s["headline"]
    assert rt.loc[h["model"], "test_false_alerts"] == h["model_false_alerts"]
    assert rt.loc[h["comparator"], "test_false_alerts"] == h["comp_false_alerts"]
    assert round(rt.loc[h["model"], "test_recall"], 4) == round(h["model_recall"], 4)
    split = pd.read_csv(EV / "engine_split.csv")
    assert (split["split"] == "test").sum() == s["test_engines"] == rt.loc[h["model"], "test_engines"]


def test_comparator_was_chosen_on_validation_not_test():
    s = json.loads((EV / "summary.json").read_text())
    ops = pd.read_csv(EV / "operating_points.csv")
    rt = ops[(ops["policy"] == "recall_target") & ops["method"].isin(["age_rule", "sensor_rule", "smoothed_sensor_rule", "composite_rule"])]
    best = rt.sort_values(["val_fa_per_engine", "method"]).iloc[0]["method"]
    assert s["comparator"] == best


@pytest.mark.slow
def test_full_regeneration_reproduces_committed_outputs(tmp_path):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        build(tmp_path, CHANGES, mode="full")
    for f in sorted(p.name for p in (tmp_path / "evaluation").iterdir()):
        assert (tmp_path / "evaluation" / f).read_bytes() == (EV / f).read_bytes(), f


def test_report_labels_test_selected_analyses_and_shows_both_cost_views(builds):
    text = (builds[0] / "report.md").read_text()
    for needle in ("exploratory, test-selected", "Supplementary readings, not the declared criteria", "Absolute difference (primary statistic)",
                   "Cost at the headline points", "Cost with cost-minimising thresholds", "Break-even miss cost", "overlapping repeated holdouts",
                   "Threshold-grid resolution", "Post-test amendment"):
        assert needle in text, needle
    body = text.split("## 10. Changes after seeing results")[0]  # the changes log may quote the retracted wording
    for banned in ("conservative", "matched test recall", "The whole pipeline repeated"):
        assert banned not in body, banned
    sel = pd.read_csv(builds[0] / "recall_floor_test_selected.csv")
    assert {"selected_threshold", "achieved_recall", "feasible_share", "recall_diff_vs_comparator"} <= set(sel.columns)


def test_changes_log_keeps_the_chronology_and_does_not_confirm_the_alternative_tie_break():
    assert "after** seeing the test result" in CHANGES and "was **not** used for any result here" in CHANGES
    assert CHANGES.index("7. **Tie-break sensitivity") < CHANGES.index("9. **Bootstrap ratio")
    assert "treat that row as a diagnosis, not a result" in CHANGES
