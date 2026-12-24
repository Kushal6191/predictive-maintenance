"""Load the NASA C-MAPSS training files and attach run-to-failure labels."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, SUBSETS

SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + SENSORS

# SHA-256 of the upstream (decompressed) text files, as recorded in data/PROVENANCE.md.
UPSTREAM_SHA256 = {
    "FD001": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "FD002": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "FD003": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "FD004": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


def raw_bytes(subset: str, root: Path = DATA_DIR) -> bytes:
    with gzip.open(Path(root) / f"train_{subset}.txt.gz", "rb") as f:
        return f.read()


def verify(root: Path = DATA_DIR) -> dict[str, bool]:
    """True per subset when the decompressed bytes match the upstream hash."""
    return {s: hashlib.sha256(raw_bytes(s, root)).hexdigest() == UPSTREAM_SHA256[s] for s in SUBSETS}


def condition_key(op1: np.ndarray, op2: np.ndarray, op3: np.ndarray) -> np.ndarray:
    """Operating condition label from the three settings (they take 1 or 6 discrete values per subset)."""
    a = np.round(op1, 0) + 0.0  # + 0.0 turns -0.0 into 0.0
    b = np.round(op2, 2) + 0.0
    c = np.round(op3, 0) + 0.0
    return np.array([f"{x:.0f}/{y:.2f}/{z:.0f}" for x, y, z in zip(a, b, c)])


def load_subset(subset: str, root: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(
        gzip.open(Path(root) / f"train_{subset}.txt.gz", "rt"), sep=r"\s+", header=None, names=COLUMNS, dtype=np.float64
    )
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df.insert(0, "subset", subset)
    df.insert(1, "engine", [f"{subset}-{u:03d}" for u in df["unit"]])
    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Remaining useful life: cycles left until the engine's last recorded cycle (RUL 0 = failure)."""
    out = df.copy()
    out["life"] = out.groupby("engine")["cycle"].transform("max")
    out["rul"] = out["life"] - out["cycle"]
    out["condition"] = condition_key(out["op1"].to_numpy(), out["op2"].to_numpy(), out["op3"].to_numpy())
    return out


def load_fleet(root: Path = DATA_DIR, subsets: tuple[str, ...] = SUBSETS) -> pd.DataFrame:
    """All requested subsets pooled, sorted by (engine, cycle). Engine ids carry the subset prefix."""
    df = pd.concat([load_subset(s, root) for s in subsets], ignore_index=True)
    df = add_labels(df)
    df = df.sort_values(["engine", "cycle"], kind="mergesort").reset_index(drop=True)
    return df


def validate_fleet(df: pd.DataFrame) -> None:
    """Raise if any engine has gaps, duplicates, missing values or does not start at cycle 1."""
    if df[SENSORS + ["op1", "op2", "op3"]].isna().any().any():
        raise ValueError("missing sensor values")
    g = df.groupby("engine")["cycle"]
    if not (g.min() == 1).all():
        raise ValueError("an engine does not start at cycle 1")
    if not (g.max() == g.count()).all() or not (df.groupby("engine")["cycle"].diff().dropna() == 1).all():
        raise ValueError("an engine has missing or duplicated cycles")
    if not df.equals(df.sort_values(["engine", "cycle"], kind="mergesort").reset_index(drop=True)):
        raise ValueError("fleet is not sorted by (engine, cycle)")
