import numpy as np
import pandas as pd
import pytest

from predmaint import analysis as an
from predmaint.alerts import Outcomes
from predmaint.config import DEFAULT


def test_bootstrap_is_seeded_and_weights_sum_to_engine_count():
    a, b, c = an.Boot.make(30, 50, 1), an.Boot.make(30, 50, 1), an.Boot.make(30, 50, 2)
    np.testing.assert_array_equal(a.idx, b.idx)
    assert not np.array_equal(a.idx, c.idx)
    assert (a.W.sum(axis=1) == 30).all() and a.W.shape == (50, 30)
    assert a.idx.min() >= 0 and a.idx.max() < 30


def test_bootstrap_weights_match_indices():
    b = an.Boot.make(10, 5, 3)
    for k in range(5):
        np.testing.assert_array_equal(np.bincount(b.idx[k], minlength=10), b.W[k])


def test_interval_ignores_nan_and_handles_empty():
    lo, hi = an.interval(np.array([1.0, 2.0, 3.0, np.nan]))
    assert 1.0 <= lo < hi <= 3.0
    assert np.isnan(an.interval(np.array([np.nan]))[0])


def test_reduction_samples_cases():
    m = np.array([0.0, 0.1, 0.0, 0.3, 0.4])
    c = np.array([0.4, 0.2, 0.0, 0.0, 0.1])
    got = an.reduction_samples(m, c)
    np.testing.assert_allclose(got, [1.0, 0.5, 0.0, -1.0, -1.0])  # last is clipped from -3 to -1


def _out(caught, fa):
    caught, fa = np.asarray(caught, bool)[:, None], np.asarray(fa, int)[:, None]
    return Outcomes(np.array([0.0]), caught, fa, np.where(caught, 25.0, np.nan))


def test_point_metrics():
    o = _out([1, 1, 0, 1], [0, 2, 1, 0])
    m = an.point_metrics(o, 0, 20.0)
    assert m["recall"] == 0.75 and m["fa"] == 0.75 and m["fa_total"] == 3 and m["warn"] == 25.0
    assert m["cost"] == pytest.approx(20 * 0.25 + 0.75)


def test_boot_metrics_center_on_point_estimates():
    o = _out([1] * 36 + [0] * 4, [0] * 20 + [1] * 20)
    b = an.boot_metrics(o, 0, an.Boot.make(40, 800, 0), 20.0)
    assert abs(b["recall"].mean() - 0.9) < 0.02 and abs(b["fa"].mean() - 0.5) < 0.03
    assert np.allclose(b["cost"], 20 * (1 - b["recall"]) + b["fa"])


def test_matched_recall_curve_picks_fewest_false_alerts_reaching_level():
    caught = np.array([[1, 1], [1, 1], [1, 0], [1, 0]], bool)  # column 1 has lower recall
    fa = np.array([[3, 0], [3, 0], [3, 0], [3, 0]])
    o = Outcomes(np.array([0.0, 1.0]), caught, fa, np.where(caught, 10.0, np.nan))

    class R:  # minimal stand-in for MethodRun
        test = o

    d = an.matched_recall_curve({"m": R()}, an.Boot.make(4, 20, 0), (0.5, 1.0))
    assert d.loc[d["recall_level"] == 0.5, "fa_per_engine"].item() == 0.0
    assert d.loc[d["recall_level"] == 1.0, "fa_per_engine"].item() == 3.0


def test_calibration_is_zero_for_perfect_and_large_for_inverted_probabilities():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(float)
    bounds = np.array([[i * 200, (i + 1) * 200] for i in range(100)])
    good = an.calibration(p, y, bounds, None)
    bad = an.calibration(1 - p, y, bounds, None)
    assert good["ece"] < 0.03 and bad["ece"] > 0.3
    assert good["brier"] < bad["brier"]
    assert good["bins"]["rows"].sum() == 20000


def test_calibration_bootstrap_contains_a_finite_interval():
    rng = np.random.default_rng(1)
    p = rng.random(4000)
    y = (rng.random(4000) < p).astype(float)
    bounds = np.array([[i * 100, (i + 1) * 100] for i in range(40)])
    c = an.calibration(p, y, bounds, an.Boot.make(40, 50, 0))
    assert c["brier_lo"] < c["brier"] < c["brier_hi"]


def test_by_group_and_terciles():
    o = _out([1, 0, 1, 1], [0, 1, 0, 2])
    d = an.by_group(o, 0, np.array(["a", "a", "b", "b"]))
    assert d["recall"].tolist() == [0.5, 1.0] and d["fa_per_engine"].tolist() == [0.5, 1.0]


def test_headline_flags_unmatched_recall_and_undefined_reduction():
    class Run:
        def __init__(self, caught, fa):
            self.name = "x"
            self.test = _out(caught, fa)
            self.recall_choice = type("C", (), {"index": 0})()

    m = Run([1] * 10, [0] * 10)
    c = Run([1] * 7 + [0] * 3, [1] * 5 + [0] * 5)
    h = an.headline(m, c, None, DEFAULT)
    assert h["reduction"] == 1.0 and not h["matched"] and not h["s1_met"]  # 30-point recall gap
    c2 = Run([1] * 10, [0] * 10)
    h2 = an.headline(m, c2, None, DEFAULT)
    assert np.isnan(h2["reduction"]) and not h2["s1_met"]
    c3 = Run([1] * 10, [1] * 5 + [0] * 5)
    h3 = an.headline(Run([1] * 10, [1] * 4 + [0] * 6), c3, None, DEFAULT)
    assert h3["reduction"] == pytest.approx(0.2) and h3["s1_met"]


def test_cost_comparison_uses_the_cost_thresholds_not_the_recall_target_thresholds():
    # two thresholds: column 0 catches everyone with 2 false alerts each, column 1 misses half with no false alerts
    caught = np.array([[1, 1], [1, 0]] * 10, bool)
    fa = np.array([[2, 0], [2, 0]] * 10)
    o = Outcomes(np.array([0.0, 1.0]), caught, fa, np.where(caught, 25.0, np.nan))

    class Choice:
        def __init__(self, index):
            self.index = index

    class Run:
        def __init__(self, recall_idx, cost_idx):
            self.test = o
            self.recall_choice = Choice(recall_idx)
            self.cost_choices = {20.0: Choice(cost_idx)}

    cheap = Run(recall_idx=1, cost_idx=0)  # recall-target column is the expensive one at r = 20; cost column is cheap
    dear = Run(recall_idx=0, cost_idx=1)
    r = an.cost_comparison(cheap, dear, an.Boot.make(20, 200, 0), DEFAULT)
    assert r["model_cost"] == pytest.approx(2.0)  # 0 misses, 2 false alerts per engine
    assert r["comp_cost"] == pytest.approx(0.5 * 20)  # half missed
    assert r["s5_met"] and r["cost_diff"] < 0
