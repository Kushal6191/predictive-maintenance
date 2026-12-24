import numpy as np
import pytest

from predmaint import alerts as A
from predmaint.analysis import alert_events
from predmaint.config import DEFAULT

from conftest import make_rul

H, L, LOCK = 50, 10, 20


def sim(score, thr=0.5):
    return A.simulate_engine(np.asarray(score, float), make_rul(len(score)), thr, H, L, LOCK)


def trace(n, hits):
    s = np.zeros(n)
    s[list(hits)] = 1.0
    return s


def test_no_alert_is_a_miss_with_no_false_alerts():
    assert sim(trace(100, [])) == (False, 0, pytest.approx(np.nan, nan_ok=True))


def test_alert_inside_the_window_is_a_catch_with_that_many_warning_cycles():
    caught, fa, w = sim(trace(100, [70]))  # RUL at index 70 is 29
    assert (caught, fa, w) == (True, 0, 29.0)


def test_window_edges_are_inclusive():
    assert sim(trace(100, [49]))[:3:2] == (True, 50.0)  # RUL 50 = horizon
    assert sim(trace(100, [48]))[:2] == (False, 1)  # RUL 51 is one cycle too early: a false alert
    assert sim(trace(100, [89]))[:3:2] == (True, 10.0)  # RUL 10 = minimum lead
    assert sim(trace(100, [90]))[0] is False  # RUL 9: too late


def test_alert_before_the_horizon_is_false_and_then_locked_out():
    caught, fa, _ = sim(trace(120, [10]))  # RUL 109
    assert (caught, fa) == (False, 1)
    # alerts at 10 (false) and 15 (inside lockout, ignored) and 31 (after lockout, RUL 88: false)
    assert sim(trace(120, [10, 15, 31]))[1] == 2


def test_false_alert_then_true_alert_counts_both():
    caught, fa, w = sim(trace(150, [10, 120]))  # RUL 139 (false), RUL 29 (true)
    assert (caught, fa, w) == (True, 1, 29.0)


def test_only_the_first_true_alert_matters_and_ends_the_engine():
    _, fa, w = sim(trace(150, [110, 120, 130]))
    assert (fa, w) == (0, 39.0)


def test_too_late_alert_is_a_miss_not_a_false_alert():
    assert sim(trace(100, [95]))[:2] == (False, 0)


def test_continuous_alarm_catches_eventually_with_many_false_alerts():
    caught, fa, w = sim(np.ones(200))
    # alerts at indices 0, 20, ..., 140 (RUL 199 down to 59) are false; the one at index 160 has RUL 39
    assert (caught, fa, w) == (True, 8, 39.0)


def test_events_agree_with_the_fast_simulator(cfg):
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(60, 300))
        score = rng.random(n)
        thr = float(rng.random())
        rul = make_rul(n)
        caught, nfa, w = A.simulate_engine(score, rul, thr, cfg.horizon, cfg.min_lead, cfg.lockout)
        ev = alert_events(score, rul, np.array([[0, n]]), thr, cfg)
        assert (ev["kind"] == "false").sum() == nfa
        assert (ev["kind"] == "caught").any() == caught
        if caught:
            assert float(ev.loc[ev["kind"] == "caught", "rul"].iloc[0]) == w


def test_outcomes_matrix_shapes_and_values():
    score = np.concatenate([trace(100, [70]), trace(100, [])])
    rul = np.concatenate([make_rul(100), make_rul(100)])
    bounds = np.array([[0, 100], [100, 200]])
    o = A.compute_outcomes(score, rul, bounds, np.array([0.5, 2.0]), DEFAULT)
    assert o.caught.shape == (2, 2)
    assert o.recall().tolist() == [0.5, 0.0]
    assert o.fa_per_engine().tolist() == [0.0, 0.0]
    assert o.cost(20.0).tolist() == [10.0, 20.0]


def test_threshold_grid_is_sorted_unique_and_built_from_given_scores_only():
    s = np.random.default_rng(1).normal(size=5000)
    g = A.threshold_grid(s, 100)
    assert (np.diff(g) > 0).all() and g.min() >= s.min() and g.max() <= s.max()
    assert len(g) <= 100


def _outcomes(recall_fa):
    """Hand-made outcomes: one column per (recall, false alerts per engine), 10 engines."""
    E = 10
    caught = np.zeros((E, len(recall_fa)), bool)
    fa = np.zeros((E, len(recall_fa)), int)
    for g, (r, f) in enumerate(recall_fa):
        caught[: int(round(r * E)), g] = True
        fa[: int(round(f * E)), g] = 1
    return A.Outcomes(np.arange(len(recall_fa), dtype=float), caught, fa, np.where(caught, 20.0, np.nan))


def test_recall_target_picks_fewest_false_alerts_among_those_that_qualify():
    o = _outcomes([(1.0, 0.8), (0.9, 0.3), (0.9, 0.2), (0.8, 0.0)])
    c = A.choose_recall_target(o, 0.9)
    assert (c.index, c.target_met) == (2, True)


def test_recall_target_ties_go_to_the_higher_threshold():
    o = _outcomes([(0.9, 0.2), (0.9, 0.2)])
    assert A.choose_recall_target(o, 0.9).index == 1


def test_unreachable_target_falls_back_to_best_recall_and_says_so():
    o = _outcomes([(0.5, 0.0), (0.7, 0.4), (0.7, 0.1)])
    c = A.choose_recall_target(o, 0.9)
    assert (c.index, c.target_met) == (2, False)


def test_min_cost_threshold_moves_with_the_cost_ratio():
    o = _outcomes([(0.5, 0.0), (0.8, 0.5), (1.0, 3.0)])
    assert A.choose_min_cost(o, 1.0).index == 0
    assert A.choose_min_cost(o, 20.0).index == 2


def test_threshold_choice_ignores_everything_but_the_validation_outcomes():
    o = _outcomes([(1.0, 0.8), (0.9, 0.3), (0.8, 0.0)])
    before = A.choose_recall_target(o, 0.9), A.choose_min_cost(o, 20.0)
    # a "test" outcome object never enters the signature: choices are pure functions of the validation Outcomes
    other = _outcomes([(0.1, 5.0), (0.2, 4.0), (0.3, 3.0)])
    assert (A.choose_recall_target(o, 0.9), A.choose_min_cost(o, 20.0)) == before
    assert A.choose_recall_target(other, 0.9) != before[0]


def test_tie_break_variants_choose_opposite_ends_of_a_false_alert_plateau():
    o = _outcomes([(1.0, 0.0), (0.95, 0.0), (0.9, 0.0), (0.5, 0.0)])
    assert A.choose_recall_target(o, 0.9, tie="high").index == 2  # highest threshold that still reaches the target
    assert A.choose_recall_target(o, 0.9, tie="low").index == 0  # lowest threshold: most recall for the same false alerts
