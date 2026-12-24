"""Leakage checks: what each stage is allowed to see."""

import numpy as np
import pytest

from predmaint.config import DEFAULT
from predmaint.experiment import Prepared, pick_comparator, prepare, run_methods, run_scorer
from predmaint.models import RULE_METHODS, fit_method
from predmaint.pipeline import fleet_for_mode
from predmaint.splits import split_engines

CFG = DEFAULT.with_(gbm_iter=15, grid_points=60)


@pytest.fixture(scope="module")
def prep(small_fleet):
    return prepare(CFG, small_fleet, with_test=True)


def test_tables_share_no_engine(prep):
    sets = {k: set(t.engines) for k, t in prep.tables.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    assert sum(len(s) for s in sets.values()) == len(prep.split)


def test_prepare_without_test_never_builds_a_test_table(small_fleet):
    p = prepare(CFG, small_fleet, with_test=False)
    assert set(p.tables) == {"train", "val"}


def test_normalizer_is_fitted_on_training_engines_only(small_fleet):
    p = prepare(CFG, small_fleet, with_test=True)
    tr_rows = small_fleet[small_fleet["engine"].map(p.split) == "train"]
    j = p.norm.sensors_[0]
    cond = "0/0.00/100"
    expected = tr_rows.loc[tr_rows["condition"] == cond, j].mean()
    assert p.norm.mean_[cond][int(j[1:]) - 1] == pytest.approx(expected)
    # adding the test engines would change the statistic, so the equality above is not an accident
    all_rows = small_fleet.loc[small_fleet["condition"] == cond, j].mean()
    assert all_rows != pytest.approx(expected, abs=1e-12)


def test_dev_and_fast_fleets_exclude_every_primary_test_engine(fleet):
    primary = split_engines(fleet, DEFAULT.split_seed, DEFAULT.frac_train, DEFAULT.frac_val)
    test_engines = {e for e, r in primary.items() if r == "test"}
    for mode in ("dev", "fast"):
        f, _ = fleet_for_mode(mode)
        assert not (set(f["engine"]) & test_engines), mode
    assert len(test_engines) == 142


def test_thresholds_do_not_depend_on_test_labels_or_scores(small_fleet):
    a = prepare(CFG, small_fleet, with_test=True)
    b = prepare(CFG, small_fleet, with_test=True)
    t = b.tables["test"]
    t.rul = t.rul[::-1].copy()  # corrupt the test labels completely
    t.X = np.random.default_rng(0).normal(size=t.X.shape)  # and the test features
    ra = run_methods(a, ("age_rule", "composite_rule", "gbm_current"))
    rb = run_methods(b, ("age_rule", "composite_rule", "gbm_current"))
    for n in ra:
        assert ra[n].recall_choice == rb[n].recall_choice
        assert ra[n].cost_choices == rb[n].cost_choices
        np.testing.assert_array_equal(ra[n].grid, rb[n].grid)
        np.testing.assert_array_equal(ra[n].val.caught, rb[n].val.caught)
    assert pick_comparator(ra) == pick_comparator(rb)
    assert not np.array_equal(ra["age_rule"].test.caught, rb["age_rule"].test.caught)  # the corruption was real


def test_validation_results_do_not_change_when_the_test_table_is_absent(small_fleet):
    with_test = run_methods(prepare(CFG, small_fleet, with_test=True), ("composite_rule", "gbm_rolling"))
    without = run_methods(prepare(CFG, small_fleet, with_test=False), ("composite_rule", "gbm_rolling"))
    for n in with_test:
        assert with_test[n].recall_choice == without[n].recall_choice
        np.testing.assert_array_equal(with_test[n].val.false_alerts, without[n].val.false_alerts)
        assert without[n].test is None


def test_model_fit_ignores_validation_and_test_rows_except_for_calibration(small_fleet):
    p = prepare(CFG, small_fleet, with_test=True)
    tr, va = p.tables["train"], p.tables["val"]
    s1 = fit_method("logreg_rolling", tr, va, CFG)
    va2 = type(va)(**{**va.__dict__})
    va2.y = va.y[::-1].copy()  # change validation labels: only the Platt step may react
    s2 = fit_method("logreg_rolling", tr, va2, CFG)
    np.testing.assert_array_equal(s1.raw(va), s2.raw(va))  # the model itself is untouched
    assert s1.info["platt_intercept"] != s2.info["platt_intercept"]


def test_rule_sensor_choice_uses_only_training_labels(small_fleet):
    p = prepare(CFG, small_fleet, with_test=True)
    tr = p.tables["train"]
    picks = [fit_method(n, tr, p.tables["val"], CFG).info for n in RULE_METHODS]
    tr.y = 1 - tr.y  # inverting training labels flips every orientation
    flipped = [fit_method(n, tr, p.tables["val"], CFG).info for n in RULE_METHODS]
    assert picks[1].get("sign") == -flipped[1].get("sign")


def test_row_level_split_would_leak_and_engine_split_does_not(small_fleet):
    """Canary for the design choice: shuffled rows share engines with training and look better than held-out engines."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = prepare(CFG, small_fleet, with_test=False)
    tr, va = p.tables["train"], p.tables["val"]
    cols = tr.columns(("cur", "m5", "m15", "sd15", "slope15", "d0"), True)
    X = np.vstack([tr.X[:, cols], va.X[:, cols]])
    y = np.concatenate([tr.y, va.y])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    cut = len(tr.y)
    row_tr, row_te = perm[:cut], perm[cut:]
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))  # noqa: E731
    auc_rows = roc_auc_score(y[row_te], mk().fit(X[row_tr], y[row_tr]).decision_function(X[row_te]))
    auc_eng = roc_auc_score(va.y, mk().fit(tr.X[:, cols], tr.y).decision_function(va.X[:, cols]))
    assert auc_rows > auc_eng  # random rows are easier than unseen engines
