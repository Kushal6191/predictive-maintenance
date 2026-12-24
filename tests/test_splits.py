import numpy as np
import pandas as pd
import pytest

from predmaint.splits import split_engines


def test_every_engine_gets_exactly_one_role(fleet):
    sp = split_engines(fleet, 2026)
    assert set(sp) == set(fleet["engine"].unique())
    assert set(sp.values()) == {"train", "val", "test"}


def test_split_is_by_engine_never_by_row(fleet):
    sp = split_engines(fleet, 2026)
    roles = fleet.assign(role=fleet["engine"].map(sp)).groupby("engine")["role"].nunique()
    assert (roles == 1).all()


def test_split_is_stratified_by_subset(fleet):
    sp = split_engines(fleet, 2026)
    t = fleet.drop_duplicates("engine").assign(role=lambda d: d["engine"].map(sp)).groupby(["subset", "role"]).size().unstack()
    assert t.loc["FD001"].to_dict() == {"test": 20, "train": 60, "val": 20}
    assert t.loc["FD002"].to_dict() == {"test": 52, "train": 156, "val": 52}
    assert t["train"].sum() == 425 and t["val"].sum() == 142 and t["test"].sum() == 142


def test_split_is_deterministic_and_seed_dependent(fleet):
    assert split_engines(fleet, 2026) == split_engines(fleet, 2026)
    assert split_engines(fleet, 2026) != split_engines(fleet, 2027)


def test_split_does_not_depend_on_row_order(fleet):
    a = split_engines(fleet, 5)
    b = split_engines(fleet.sample(frac=1.0, random_state=1), 5)
    assert a == b


def test_split_rejects_bad_fractions(small_fleet):
    for tr, va in ((0.0, 0.2), (0.9, 0.2), (0.6, 0.0), (1.0, 0.1)):
        with pytest.raises(ValueError):
            split_engines(small_fleet, 1, tr, va)


def test_disjoint_roles_on_resplits(fleet):
    for seed in (1000, 1001):
        sp = split_engines(fleet, seed)
        s = pd.Series(sp)
        groups = [set(s[s == r].index) for r in ("train", "val", "test")]
        assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
