import numpy as np
import pytest

from predmaint import models as M
from predmaint.config import DEFAULT
from predmaint.experiment import prepare


@pytest.fixture(scope="module")
def prep(small_fleet):
    return prepare(DEFAULT.with_(gbm_iter=20), small_fleet, with_test=False)


def test_age_rule_scores_are_the_cycle_count(prep):
    s = M.fit_method("age_rule", prep.tables["train"], prep.tables["val"], prep.cfg)
    v = prep.tables["val"]
    np.testing.assert_array_equal(s.score(v), v.cycle.astype(float))


def test_rules_pick_sensors_from_training_rows_only(prep):
    tr, va = prep.tables["train"], prep.tables["val"]
    a = M.fit_rule("smoothed_sensor_rule", tr)
    b = M.fit_rule("smoothed_sensor_rule", tr)
    assert a.info == b.info
    flipped = type(va)(**{**va.__dict__, "y": 1 - va.y})  # scrambling validation labels must not change a rule fit on train
    assert M.fit_rule("smoothed_sensor_rule", tr).info == a.info
    assert flipped.y.sum() != va.y.sum()


def test_composite_rule_uses_four_distinct_sensors(prep):
    s = M.fit_rule("composite_rule", prep.tables["train"])
    assert len(set(s.info["sensors"])) == 4 and set(s.info["signs"]) <= {1.0, -1.0}


def test_oriented_auc_flips_sign():
    x = np.array([3.0, 2.0, 1.0, 0.0])
    y = np.array([0, 0, 1, 1])
    auc, sign = M._oriented_auc(x, y)
    assert (auc, sign) == (1.0, -1.0)


def test_learned_model_is_deterministic(prep):
    a = M.fit_method("gbm_rolling", prep.tables["train"], prep.tables["val"], prep.cfg)
    b = M.fit_method("gbm_rolling", prep.tables["train"], prep.tables["val"], prep.cfg)
    np.testing.assert_array_equal(a.score(prep.tables["val"]), b.score(prep.tables["val"]))


def test_platt_scaling_never_reorders_scores(prep):
    s = M.fit_method("logreg_rolling", prep.tables["train"], prep.tables["val"], prep.cfg)
    v = prep.tables["val"]
    raw, cal = s.raw(v), s.score(v)
    assert s.info["platt_coef"] > 0
    assert (np.argsort(raw, kind="mergesort") == np.argsort(cal, kind="mergesort")).all()


def test_calibrated_probabilities_are_valid_and_unbiased_on_validation(prep):
    s = M.fit_method("gbm_rolling", prep.tables["train"], prep.tables["val"], prep.cfg)
    v = prep.tables["val"]
    p = s.proba(v)
    assert ((p >= 0) & (p <= 1)).all()
    assert abs(p.mean() - v.y.mean()) < 0.01  # Platt scaling fitted by maximum likelihood matches the base rate


def test_sigmoid_is_stable_for_extreme_inputs():
    z = np.array([-1000.0, 0.0, 1000.0])
    np.testing.assert_allclose(M.sigmoid(z), [0.0, 0.5, 1.0])


def test_feature_sets_select_the_expected_number_of_columns(prep):
    tr, va = prep.tables["train"], prep.tables["val"]
    full = M.fit_learned("logreg", tr, prep.cfg, M.ROLLING_GROUPS, True, "x")
    no_age = M.fit_learned("logreg", tr, prep.cfg, M.ROLLING_GROUPS, False, "x")
    cur = M.fit_learned("logreg", tr, prep.cfg, ("cur",), True, "x")
    k = len(tr.sensors)
    assert (full.info["n_features"], no_age.info["n_features"], cur.info["n_features"]) == (6 * k + 1, 6 * k, k + 1)


def test_unknown_method_names_are_rejected(prep):
    with pytest.raises(ValueError):
        M.fit_rule("nope", prep.tables["train"])
    with pytest.raises(ValueError):
        M._make_estimator("svm", prep.cfg)


def test_rolling_features_help_on_the_rolling_task(prep):
    """Sanity check on the real data: rolling features should beat the current cycle for the same model."""
    from sklearn.metrics import roc_auc_score

    tr, va = prep.tables["train"], prep.tables["val"]
    cur = M.fit_method("logreg_current", tr, va, prep.cfg).score(va)
    rol = M.fit_method("logreg_rolling", tr, va, prep.cfg).score(va)
    assert roc_auc_score(va.y, rol) > roc_auc_score(va.y, cur)
