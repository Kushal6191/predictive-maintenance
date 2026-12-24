import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predmaint import data
from predmaint.config import DATA_DIR, SUBSETS

ROOT = Path(__file__).resolve().parent.parent


def test_committed_files_match_upstream_hashes():
    assert data.verify() == {s: True for s in SUBSETS}


def test_hashes_are_recorded_in_provenance():
    text = (ROOT / "data" / "PROVENANCE.md").read_text()
    for s, h in data.UPSTREAM_SHA256.items():
        assert h in text, s
    assert hashlib.sha256((DATA_DIR / "NASA_readme.txt").read_bytes()).hexdigest() in text


def test_provenance_states_source_citation_and_licence():
    text = (ROOT / "data" / "PROVENANCE.md").read_text()
    for needle in ("Saxena", "PHM08", "not specified", "raw.githubusercontent.com", "ed40e40e38f95fcfb84a8f48972a3f22a46fbb1d", "simulat"):
        assert needle in text, needle


def test_fleet_shape_and_counts(fleet):
    assert fleet["engine"].nunique() == 709
    assert len(fleet) == 160359
    counts = fleet.groupby("subset")["engine"].nunique().to_dict()
    assert counts == {"FD001": 100, "FD002": 260, "FD003": 100, "FD004": 249}


def test_engine_ids_do_not_collide_across_subsets(fleet):
    # unit numbers repeat across subsets; the prefixed id must still identify one subset
    assert fleet.groupby("engine")["subset"].nunique().max() == 1
    assert fleet["unit"].nunique() < fleet["engine"].nunique()


def test_rul_counts_down_to_zero_at_failure(fleet):
    last = fleet.groupby("engine").tail(1)
    assert (last["rul"] == 0).all()
    first = fleet.groupby("engine").head(1)
    assert (first["rul"] == first["life"] - 1).all()
    within = fleet.groupby("engine")["rul"].diff().dropna()
    assert (within == -1).all()


def test_operating_conditions(fleet):
    per = fleet.groupby("subset")["condition"].nunique().to_dict()
    assert per == {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


def test_fleet_validates_and_has_no_missing_values(fleet):
    data.validate_fleet(fleet)
    assert not fleet.isna().any().any()


def test_validate_fleet_rejects_gaps_duplicates_and_disorder(small_fleet):
    gap = small_fleet.drop(small_fleet.index[5]).reset_index(drop=True)
    with pytest.raises(ValueError):
        data.validate_fleet(gap)
    dup = pd.concat([small_fleet, small_fleet.iloc[[3]]], ignore_index=True)
    with pytest.raises(ValueError):
        data.validate_fleet(dup)
    shuffled = small_fleet.sample(frac=1.0, random_state=0).reset_index(drop=True)
    with pytest.raises(ValueError):
        data.validate_fleet(shuffled)
    nan = small_fleet.copy()
    nan.loc[0, "s3"] = np.nan
    with pytest.raises(ValueError):
        data.validate_fleet(nan)


def test_gzip_copies_decompress_to_text_with_26_columns():
    first = gzip.open(DATA_DIR / "train_FD001.txt.gz", "rt").readline().split()
    assert len(first) == 26


def test_condition_key_merges_negative_zero():
    k = data.condition_key(np.array([-0.0, 0.0]), np.array([0.0, -0.0]), np.array([100.0, 100.0]))
    assert k[0] == k[1]
