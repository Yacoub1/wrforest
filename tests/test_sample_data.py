"""Integrity checks for the committed use-case sample (data/sample, SPEC §4)."""

from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
COLUMNS = ["t", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "x", "y", "z", "vx", "vy", "vz"]
FILES = [f"{s}_demo{k}.parquet" for s in ("HH", "HR") for k in range(1, 6)]


def test_sample_is_small():
    assert sum((SAMPLE / f).stat().st_size for f in FILES) < 2 * 1024 * 1024


@pytest.mark.parametrize("name", FILES)
def test_sample_schema_and_values(name):
    df = pd.read_parquet(SAMPLE / name)
    assert list(df.columns) == [*COLUMNS, "demo_id", "source"]
    source, demo = name.split("_demo")
    assert (df["source"] == source).all()
    assert (df["demo_id"] == int(demo[0])).all()
    values = df[COLUMNS].to_numpy()
    assert np.isfinite(values).all()
    t = df["t"].to_numpy()
    assert t[0] == 0.0
    assert np.all(np.diff(t) > 0)
    # Rough physical bounds: forces in N, positions in m, speeds in m/s.
    assert np.abs(df[["Fx", "Fy", "Fz"]].to_numpy()).max() < 500
    assert np.abs(df[["x", "y", "z"]].to_numpy()).max() < 5
    assert np.linalg.norm(df[["vx", "vy", "vz"]].to_numpy(), axis=1).max() < 1.0
