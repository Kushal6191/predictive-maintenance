import numpy as np
import pandas as pd
import pytest

from predmaint.config import DEFAULT
from predmaint.data import load_fleet


@pytest.fixture(scope="session")
def fleet() -> pd.DataFrame:
    return load_fleet()


@pytest.fixture(scope="session")
def small_fleet(fleet) -> pd.DataFrame:
    """Every 12th engine (about 59 engines, all four subsets): enough for feature and split tests."""
    keep = sorted(fleet["engine"].unique())[::12]
    return fleet[fleet["engine"].isin(keep)].reset_index(drop=True)


@pytest.fixture()
def cfg():
    return DEFAULT


def make_rul(n: int) -> np.ndarray:
    """RUL trace of an engine that lives n cycles: n-1, ..., 0."""
    return np.arange(n - 1, -1, -1)
