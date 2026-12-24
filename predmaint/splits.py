"""Engine-level train/validation/test split. Rows of one engine always stay together."""

from __future__ import annotations

import numpy as np
import pandas as pd


def split_engines(
    fleet: pd.DataFrame, seed: int, frac_train: float = 0.6, frac_val: float = 0.2
) -> dict[str, str]:
    """Map engine id -> 'train' | 'val' | 'test', stratified by subset.

    Within each subset the engines are sorted, permuted with a seeded generator, then cut by rounded
    counts. The result depends only on the engine ids, their subsets and the seed, not on row order.
    """
    if not 0 < frac_train < 1 or not 0 < frac_val < 1 or frac_train + frac_val >= 1:
        raise ValueError("fractions must leave room for a test share")
    rng = np.random.default_rng(seed)
    per = fleet[["subset", "engine"]].drop_duplicates()
    out: dict[str, str] = {}
    for subset in sorted(per["subset"].unique()):
        ids = np.array(sorted(per.loc[per["subset"] == subset, "engine"]))
        perm = ids[rng.permutation(len(ids))]
        n_tr = int(round(frac_train * len(ids)))
        n_va = int(round(frac_val * len(ids)))
        for i, e in enumerate(perm):
            out[str(e)] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    return out
