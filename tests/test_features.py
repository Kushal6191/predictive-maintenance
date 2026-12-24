import numpy as np
import pytest

from predmaint import features as F
from predmaint.config import DEFAULT
from predmaint.data import SENSORS


@pytest.fixture(scope="module")
def z():
    return np.random.default_rng(3).normal(size=(60, 4))


def test_trailing_mean_matches_brute_force(z):
    got = F.trailing_mean(z, 7)
    for t in (0, 3, 6, 7, 30, 59):
        np.testing.assert_allclose(got[t], z[max(0, t - 6) : t + 1].mean(axis=0), atol=1e-12)


def test_trailing_std_matches_brute_force(z):
    got = F.trailing_std(z, 15)
    for t in (0, 1, 14, 15, 59):
        np.testing.assert_allclose(got[t], z[max(0, t - 14) : t + 1].std(axis=0), atol=1e-9)


def test_trailing_slope_matches_polyfit_and_is_zero_for_short_windows(z):
    got = F.trailing_slope(z, 15)
    assert (got[:2] == 0).all()
    for t in (2, 5, 14, 30, 59):
        w = z[max(0, t - 14) : t + 1]
        ref = np.polyfit(np.arange(len(w)), w, 1)[0]
        np.testing.assert_allclose(got[t], ref, atol=1e-9)


def test_slope_of_a_line_is_its_gradient():
    line = (0.5 * np.arange(40))[:, None]
    np.testing.assert_allclose(F.trailing_slope(line, 15)[5:], 0.5, atol=1e-9)


def test_start_level_uses_no_future_cycle():
    a = np.arange(30, dtype=float)[:, None]
    b = a.copy()
    b[5:] += 1000  # change everything after cycle index 4
    np.testing.assert_allclose(F.start_level(a, 10)[:5], F.start_level(b, 10)[:5])
    assert F.start_level(a, 10)[0, 0] == 0.0 and F.start_level(a, 10)[29, 0] == pytest.approx(4.5)


def test_engine_features_are_causal(z):
    full = F.engine_features(z)
    for cut in (10, 25, 40):
        part = F.engine_features(z[:cut])
        for g in F.GROUPS:
            np.testing.assert_allclose(full[g][:cut], part[g], atol=1e-9, err_msg=g)


def test_build_features_are_causal_on_real_engines(small_fleet):
    norm = F.Normalizer().fit(small_fleet)
    eng = small_fleet["engine"].iloc[0]
    one = small_fleet[small_fleet["engine"] == eng]
    full = F.build_features(one, norm, DEFAULT.horizon)
    prefix = F.build_features(one.iloc[:80], norm, DEFAULT.horizon)
    np.testing.assert_allclose(full.X[:80], prefix.X, atol=1e-9)


def test_future_corruption_does_not_change_past_features(small_fleet):
    norm = F.Normalizer().fit(small_fleet)
    one = small_fleet[small_fleet["engine"] == small_fleet["engine"].iloc[0]].copy()
    base = F.build_features(one, norm, DEFAULT.horizon)
    bad = one.copy()
    bad.loc[bad.index[100:], SENSORS] = 1e6
    changed = F.build_features(bad, norm, DEFAULT.horizon)
    np.testing.assert_allclose(base.X[:100], changed.X[:100], atol=1e-9)


def test_build_features_does_not_mutate_its_input(small_fleet):
    norm = F.Normalizer().fit(small_fleet)
    before = small_fleet.copy(deep=True)
    F.build_features(small_fleet, norm, 50)
    assert before.equals(small_fleet)


def test_normalizer_statistics_come_from_the_fitted_rows_only(small_fleet):
    train = small_fleet[small_fleet["subset"] == "FD001"]
    n = F.Normalizer().fit(train)
    other = small_fleet[small_fleet["subset"] != "FD001"]
    mean_before = {k: v.copy() for k, v in n.mean_.items()}
    n.transform(other[other["condition"].isin(n.mean_)] if len(other) else other)
    for k, v in mean_before.items():
        np.testing.assert_array_equal(n.mean_[k], v)
    j = SENSORS.index(n.sensors_[0])
    np.testing.assert_allclose(n.mean_["0/0.00/100"][j], train[n.sensors_[0]].mean())


def test_normalised_training_sensors_have_zero_mean_unit_std(small_fleet):
    n = F.Normalizer().fit(small_fleet)
    Z = n.transform(small_fleet)
    for c in small_fleet["condition"].unique():
        m = (small_fleet["condition"] == c).to_numpy()
        np.testing.assert_allclose(Z[m].mean(axis=0), 0, atol=1e-8)
        raw_std = small_fleet.loc[m, n.sensors_].std(ddof=0).to_numpy()
        varying = raw_std > n.min_std
        np.testing.assert_allclose(Z[m].std(axis=0)[varying], 1, atol=1e-6)
        assert (Z[m].std(axis=0)[~varying] == 0).all()  # a sensor flat inside one condition maps to 0, not to NaN


def test_constant_sensors_are_dropped(small_fleet):
    n = F.Normalizer().fit(small_fleet)
    assert "s1" not in n.sensors_ and "s5" not in n.sensors_ and "s18" not in n.sensors_ and "s19" not in n.sensors_
    assert len(n.sensors_) == 17


def test_unseen_operating_condition_is_an_error(small_fleet):
    n = F.Normalizer().fit(small_fleet[small_fleet["subset"] == "FD001"])
    with pytest.raises(KeyError):
        n.transform(small_fleet[small_fleet["subset"] == "FD002"])


def test_unfitted_normalizer_refuses():
    with pytest.raises(RuntimeError):
        F.Normalizer().transform(None)


def test_table_labels_and_bounds(small_fleet):
    n = F.Normalizer().fit(small_fleet)
    t = F.build_features(small_fleet, n, 50)
    assert not np.isnan(t.X).any()
    assert ((t.rul <= 50).astype(int) == t.y).all()
    assert t.bounds[0, 0] == 0 and t.bounds[-1, 1] == len(t) and (t.bounds[1:, 0] == t.bounds[:-1, 1]).all()
    assert len(set(t.engines)) == len(t.bounds)
    assert t.names[-1] == "age" and len(t.names) == t.X.shape[1]


def test_column_selection_by_group(small_fleet):
    n = F.Normalizer().fit(small_fleet)
    t = F.build_features(small_fleet, n, 50)
    k = len(n.sensors_)
    assert len(t.columns(("cur",), age=True)) == k + 1
    assert len(t.columns(F.GROUPS, age=False)) == 6 * k
    assert len(t.columns(F.GROUPS, age=True)) == 6 * k + 1
