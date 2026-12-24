"""Regression tests for the independent review findings (each fix has at least one test here)."""

import numpy as np
import pandas as pd
import pytest

from predmaint import alerts as A
from predmaint import analysis as an
from predmaint import data, models as M
from predmaint.alerts import Outcomes
from predmaint.config import DEFAULT, Config
from predmaint.experiment import prepare

from conftest import make_rul


def _out(caught, fa):
    caught, fa = np.asarray(caught, bool)[:, None], np.asarray(fa, int)[:, None]
    return Outcomes(np.array([0.0]), caught, fa, np.where(caught, 25.0, np.nan))


class _Choice:
    def __init__(self, index):
        self.index = index


class _Run:
    name = "x"

    def __init__(self, caught, fa):
        self.test = _out(caught, fa)
        self.recall_choice = _Choice(0)
        self.cost_choices = {20.0: _Choice(0)}


# ---- H1: bootstrap ratio is not clipped
def test_negative_reductions_are_not_clipped_and_zero_denominator_is_undefined():
    got = an.reduction_samples(np.array([5.0, 0.0, 3.0]), np.array([1.0, 0.0, 0.0]))
    assert got[0] == -4.0 and np.isnan(got[1]) and np.isnan(got[2])


def test_original_convention_is_kept_for_audit():
    got = an.reduction_samples_original(np.array([5.0, 0.0, 3.0]), np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(got, [-1.0, 0.0, -1.0])


def test_poisson_interval_matches_known_values():
    lo, hi = an.poisson_interval(0)
    assert lo == 0.0 and hi == pytest.approx(3.689, abs=1e-3)
    lo, hi = an.poisson_interval(5)
    assert (lo, hi) == (pytest.approx(1.623, abs=1e-3), pytest.approx(11.668, abs=1e-3))


# ---- H2: declared vs stricter verdicts
def test_declared_s2_and_s5_are_reported_separately_from_stricter_readings():
    m, c = _Run([1] * 10, [0] * 10), _Run([1] * 7 + [0] * 3, [1] * 5 + [0] * 5)  # 30-point recall gap, so S1 fails
    h = an.headline(m, c, an.Boot.make(10, 300, 0), DEFAULT)
    assert not h["s1_met"]
    assert h["s2_met"] == (h["reduction_lo"] > 0)  # declared S2 does not require S1
    assert h["s2_strict"] == (h["s2_met"] and h["s1_met"])
    r = an.cost_comparison(_Run([1] * 10, [0] * 10), _Run([1] * 10, [3] * 10), an.Boot.make(10, 300, 0), DEFAULT)
    assert r["s5_met"] == (r["model_cost"] < r["comp_cost"])
    assert r["s5_strict"] == (r["cost_diff_hi"] < 0)


# ---- H3: test-selected recall floor
def test_floor_selected_on_test_reports_threshold_achieved_recall_and_feasibility():
    caught = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0]], bool)
    fa = np.array([[3, 1, 0]] * 4)
    o = Outcomes(np.array([0.0, 1.0, 2.0]), caught, fa, np.where(caught, 10.0, np.nan))

    class R:
        test = o

    d = an.floor_selected_on_test({"m": R(), "c": R()}, "c", an.Boot.make(4, 30, 0), (0.5, 1.0, 1.1))
    m = d[d["method"] == "m"].set_index("recall_floor")
    assert m.loc[0.5, "selected_threshold"] == 1.0 and m.loc[0.5, "achieved_recall"] == 0.5 and m.loc[0.5, "false_alerts"] == 4
    assert m.loc[1.0, "selected_threshold"] == 0.0 and m.loc[1.0, "achieved_recall"] == 1.0
    assert not m.loc[1.1, "feasible"] and m.loc[1.0, "feasible_share"] == 1.0
    assert m.loc[0.5, "recall_diff_vs_comparator"] == 0.0


# ---- H4: both costs, break-even
def test_headline_reports_cost_totals_and_breakeven_miss_cost():
    m = _Run([1] * 8 + [0] * 2, [0] * 8 + [1] * 2)  # 2 misses, 2 false alerts
    c = _Run([1] * 10, [1] * 5 + [0] * 5)  # 0 misses, 5 false alerts
    h = an.headline(m, c, None, DEFAULT)
    assert h["model_cost_total"] == 20 * 2 + 2 and h["comp_cost_total"] == 5
    assert h["breakeven_miss_cost"] == pytest.approx((5 - 2) / 2)
    h2 = an.headline(c, c, None, DEFAULT)
    assert np.isnan(h2["breakeven_miss_cost"])


def test_total_cost_is_an_exact_integer_sum():
    o = Outcomes(np.array([0.0]), np.array([[1], [0], [0]], bool), np.array([[1], [2], [0]]), np.full((3, 1), np.nan))
    assert o.total_cost(20.0)[0] == 20 * 2 + 3 and o.total_cost(20.0).dtype.kind in "if"
    assert o.cost(20.0)[0] == pytest.approx(43 / 3)


# ---- H5: sparse events
def test_sparse_event_summary_counts_engines_and_leave_one_out():
    m, c = _Run([1] * 6, [0, 0, 0, 0, 0, 1]), _Run([1] * 6, [3, 0, 1, 0, 0, 1])
    df, s = an.sparse_event_summary(m, c, np.array(list("abcdef")), np.array(["S"] * 6), DEFAULT)
    assert s["model_false_alerts"] == 1 and s["comp_false_alerts"] == 5 and s["comp_engines_with_false_alert"] == 3
    assert s["engines_with_false_alert_in_both"] == 1
    assert s["loo_worst_engine"] == "a" and s["loo_difference_min"] == 1.0 and s["loo_difference_max"] == 4.0
    assert len(df) == 6 and s["model_fa_per_100_exact_lo"] == pytest.approx(an.poisson_interval(1)[0] * 100 / 6)


# ---- H6: exact thresholds
def test_exact_outcomes_equal_direct_simulation_at_every_threshold():
    rng = np.random.default_rng(3)
    sizes = [60, 80, 70, 90]
    bounds = np.cumsum([0] + sizes)
    bounds = np.c_[bounds[:-1], bounds[1:]]
    rul = np.concatenate([make_rul(n) for n in sizes])
    score = np.round(rng.normal(size=len(rul)) + (rul < 40) * 1.2, 1)  # rounded: ties
    grid = A.exact_grid(score)
    assert grid[-1] > score.max() and len(grid) == len(np.unique(score)) + 1
    fast = A.compute_outcomes(score, rul, bounds, grid, DEFAULT)
    for g in range(0, len(grid), 7):
        for e, (s, t) in enumerate(bounds):
            c, f, w = A.simulate_engine(score[s:t], rul[s:t], grid[g], 50, 10, 20)
            assert (fast.caught[e, g], fast.false_alerts[e, g]) == (c, f)
            assert np.isnan(fast.warning[e, g]) if not c else fast.warning[e, g] == w
    assert fast.recall()[-1] == 0.0  # never-alert threshold


def test_mapping_path_matches_direct_path_for_off_grid_thresholds():
    rng = np.random.default_rng(4)
    sizes = [50, 60]
    b = np.cumsum([0] + sizes)
    bounds = np.c_[b[:-1], b[1:]]
    rul = np.concatenate([make_rul(n) for n in sizes])
    score = rng.normal(size=len(rul))
    thr = np.linspace(-3, 3, 200)  # E*G > rows so the mapping path is taken
    fast = A.compute_outcomes(score, rul, bounds, thr, DEFAULT)
    for g in range(0, 200, 11):
        for e, (s, t) in enumerate(bounds):
            c, f, _ = A.simulate_engine(score[s:t], rul[s:t], thr[g], 50, 10, 20)
            assert (fast.caught[e, g], fast.false_alerts[e, g]) == (c, f)


# ---- M3: tie-break order and non-monotone recall
def test_tie_break_orders_are_deterministic_and_documented_as_not_predeclared():
    # three thresholds with equal validation FA; the middle one has the highest recall
    caught = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1], [0, 1, 0]], bool)
    fa = np.zeros((4, 3), int)
    o = Outcomes(np.array([0.0, 1.0, 2.0]), caught, fa, np.where(caught, 5.0, np.nan))
    assert A.choose_recall_target(o, 0.5, "high").index == 2
    assert A.choose_recall_target(o, 0.5, "low").index == 0
    assert A.choose_recall_target(o, 0.5, "recall").index == 1
    assert "NOT in docs/PREDECLARATION.md" in A.choose_recall_target.__doc__
    assert "pre-declared" not in A.choose_recall_target.__doc__.split("Ties")[0]


def test_recall_can_rise_with_the_threshold_because_of_the_lockout():
    n = 60  # RUL at index i is 59 - i; i=7 -> RUL 52 (false alert), i=14..19 -> RUL 45..40
    score = np.zeros(n)
    score[7] = 0.6
    score[14:20] = 1.0
    rul = make_rul(n)
    low = A.simulate_engine(score, rul, 0.5, 50, 10, 20)
    high = A.simulate_engine(score, rul, 0.9, 50, 10, 20)
    assert low[0] is False or not low[0]
    assert high[0] and low[1] == 1
    o = A.compute_outcomes(score, rul, np.array([[0, n]]), np.array([0.5, 0.9]), DEFAULT)
    assert an.recall_nonmonotone(o)["pairs_where_recall_rises"] == 1


# ---- LOW: validation of inputs
def test_lockout_and_lead_validation():
    with pytest.raises(ValueError):
        A.simulate_engine(np.zeros(10), make_rul(10), 0.5, 50, 10, 0)
    with pytest.raises(ValueError):
        A.simulate_engine(np.zeros(10), make_rul(10), 0.5, 50, 60, 20)
    with pytest.raises(ValueError):
        Config(lockout=0)
    with pytest.raises(ValueError):
        Config(min_lead=51)


def test_prepare_rejects_an_incomplete_split(small_fleet, monkeypatch):
    import predmaint.experiment as ex

    real = ex.split_engines
    monkeypatch.setattr(ex, "split_engines", lambda *a, **k: {k_: v for i, (k_, v) in enumerate(real(*a, **k).items()) if i > 0})
    with pytest.raises(ValueError, match="cover every engine"):
        prepare(DEFAULT, small_fleet, with_test=False)


def test_validate_fleet_rejects_a_duplicate_and_a_gap_that_cancel(small_fleet):
    one = small_fleet[small_fleet["engine"] == small_fleet["engine"].iloc[0]].copy().reset_index(drop=True)
    data.validate_fleet(one)
    bad = one.copy()
    bad.loc[5, "cycle"] = 5  # duplicate of cycle 5 at index 4; cycle 6 missing; max == count still holds
    with pytest.raises(ValueError):
        data.validate_fleet(bad)


def test_alert_events_empty_table_has_stable_dtypes_and_supports_indexing():
    ev = an.alert_events(np.zeros(30), make_rul(30), np.array([[0, 30]]), 5.0, DEFAULT)
    assert len(ev) == 0 and {"engine_idx", "cycle_idx", "rul", "kind"} <= set(ev.columns)
    assert ev["engine_idx"].dtype.kind == "i" and ev["rul"].dtype.kind in "if"
    assert an.in_service_mask(ev, np.array([[0, 30]])).all()


def test_in_service_mask_cuts_rows_after_the_first_terminal_alert():
    ev = an.alert_events(np.r_[np.zeros(20), 1.0, np.zeros(39)], make_rul(60), np.array([[0, 60]]), 0.5, DEFAULT)
    m = an.in_service_mask(ev, np.array([[0, 60]]))
    assert ev["kind"].tolist() == ["caught"] and m.sum() == 21


# ---- Platt sign flag
def test_platt_flags_a_non_monotone_calibration(small_fleet):
    prep = prepare(DEFAULT.with_(gbm_iter=10), small_fleet, with_test=False)
    tr, va = prep.tables["train"], prep.tables["val"]
    s = M.fit_learned("logreg", tr, prep.cfg, ("current",), True, "logreg_current")
    ok = M.calibrate(s, va)
    assert ok.info["platt_monotone"] and ok.info["platt_coef"] > 0
    flipped = type(va)(**{**va.__dict__, "y": 1 - va.y})
    bad = M.calibrate(s, flipped)
    assert not bad.info["platt_monotone"] and bad.info["platt_coef"] <= 0


# ---- M1: actionable label
def test_actionable_variant_trains_without_the_last_rows_before_failure(small_fleet):
    prep = prepare(DEFAULT.with_(gbm_iter=10), small_fleet, with_test=False)
    tr = prep.tables["train"]
    a = M.fit_learned("logreg", tr, prep.cfg, ("rolling",), True, "x", actionable=True)
    b = M.fit_learned("logreg", tr, prep.cfg, ("rolling",), True, "x", actionable=False)
    assert not np.allclose(a.score(prep.tables["val"]), b.score(prep.tables["val"]))
    assert (tr.rul < prep.cfg.min_lead).any()
    assert "gbm_rolling_actionable" in M.EXTRA_METHODS and "tuned_rule" in M.EXTRA_METHODS


# ---- M4: calibration statistics
def test_calib_stats_effective_bins_and_engine_weighting():
    p = np.r_[np.full(50, 0.1), np.full(50, 0.1), np.full(10, 0.9)]
    y = np.r_[np.zeros(100), np.ones(10)]
    eng = np.r_[np.zeros(100, int), np.ones(10, int)]
    s = an.calib_stats(p, y, eng, np.ones(110, bool))
    assert s["effective_bins"] < 10 and s["rows"] == 110 and s["engines"] == 2
    w = an.calib_stats(p, y, eng, np.ones(110, bool), engine_weighted=True)
    assert w["brier"] != s["brier"]
    none = an.calib_stats(p, y, eng, np.zeros(110, bool))
    assert none["rows"] == 0 and np.isnan(none["ece"])


# ---- M5: warning extras
def test_warning_extras_pairs_engines_both_caught_and_counts_shares():
    class R:
        def __init__(self, w):
            w = np.array(w, float)[:, None]
            c = np.isfinite(w)
            self.test = Outcomes(np.array([0.0]), c, np.zeros_like(c, int), w)
            self.recall_choice = _Choice(0)

    runs = {"m": R([30, 20, np.nan, 45]), "c": R([20, 25, 40, np.nan])}
    shares, ex = an.warning_extras(runs, "m", "c", an.Boot.make(4, 50, 0))
    assert ex["engines_caught_by_both"] == 2 and ex["model_only"] == 1 and ex["comp_only"] == 1
    assert ex["paired_median_warning_diff"] == pytest.approx((10 - 5) / 2)
    m = shares.set_index("method").loc["m"]
    assert m["caught"] == 3 and m["share_caught_with_20plus_cycles"] == 0.75 and m["share_caught_with_40plus_cycles"] == 0.25


# ---- M8/M7: cost scenarios and policy comparison
def test_cost_scenarios_baseline_row_equals_the_plain_cost():
    m, c = _Run([1] * 8 + [0] * 2, [0] * 8 + [1] * 2), _Run([1] * 10, [1] * 5 + [0] * 5)
    d = an.cost_scenarios(m, c, DEFAULT, "recall_target")
    base = d[(d["planned_repair_cost"] == 0) & (d["inspection_accuracy"] == 1) & (d["life_cost_per_cycle"] == 0)].iloc[0]
    assert base["model_cost_per_engine"] == pytest.approx((20 * 2 + 2) / 10) and base["comparator_cost_per_engine"] == pytest.approx(0.5)
    assert len(d) == 27 and (d["model_cost_per_engine"] >= base["model_cost_per_engine"] - 1e-12).all()


# ---- M6: tuned rule uses training engines only and is deterministic
def test_tuned_rule_ignores_validation_labels_and_is_deterministic(small_fleet):
    prep = prepare(DEFAULT.with_(gbm_iter=10), small_fleet, with_test=False)
    tr, va = prep.tables["train"], prep.tables["val"]
    a, b = M.fit_tuned_rule(tr, prep.cfg), M.fit_tuned_rule(tr, prep.cfg)
    assert a.info == b.info
    np.testing.assert_array_equal(a.score(va), b.score(va))
    flipped = type(va)(**{**va.__dict__, "y": 1 - va.y})
    np.testing.assert_array_equal(a.score(flipped), a.score(va))
