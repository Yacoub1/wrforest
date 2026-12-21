"""Load the co-manipulation demonstrations (``data/README.md``) for the notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
FEATURES = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]  # wrench, F/T sensor frame [N, N·m]
TARGETS = ["vx", "vy", "vz"]  # object velocity, VICON world frame [m/s]
SOURCES = ("HH", "HR")
DEMOS = (1, 2, 3, 4, 5)

# Roles of the five demonstrations of each source (paper §5.2, SPEC §1.4).
ROLES = {
    1: "grow the trees",
    2: "tune the random forest",
    3: "fit the tree weights",
    4: "tune the WRF",
    5: "unseen test",
}


def load_demo(
    source: str, demo: int, kind: Literal["sample", "processed"] = "sample"
) -> pd.DataFrame:
    """Return one demonstration as a DataFrame (columns as in ``data/README.md``)."""
    if source not in SOURCES or demo not in DEMOS:
        raise ValueError(f"Unknown demonstration {source} {demo}.")
    return pd.read_parquet(DATA_DIR / kind / f"{source}_demo{demo}.parquet")


def load_source(
    source: str, kind: Literal["sample", "processed"] = "sample"
) -> dict[int, pd.DataFrame]:
    """Return the five demonstrations of one source, keyed by demo number."""
    return {k: load_demo(source, k, kind) for k in DEMOS}
