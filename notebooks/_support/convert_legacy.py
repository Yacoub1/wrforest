"""Convert the co-manipulation demonstrations into tidy Parquet files (SPEC §4).

Reads the synchronised ROS exports of the ten demonstrations used in Al-Yacoub et al., RCIM 69
(2021) 102111, from the read-only legacy folder, and writes::

    data/processed/{HH,HR}_demo{1..5}.parquet   full rate
    data/sample/{HH,HR}_demo{1..5}.parquet      decimated to ~50 Hz, small enough for CI

The legacy folder is only read. Outputs are written inside this repository only, and re-running
the script produces the same files (idempotent).

Usage (from the repository root)::

    poetry run python notebooks/_support/convert_legacy.py [--legacy-dir DIR] [--no-sample]

``--legacy-dir`` defaults to ``$WRF_LEGACY_DIR`` or ``./old_files``; the demos are read from
``<legacy-dir>/moving_object_with_robot/data/``.

Conversion choices (see ``data/README.md`` for the full rationale):

- Force: compensated NetFT counts * 1e-6 → N, the scaling the legacy notebooks used
  (``Models_Evaluation_RF_Stochastic_weighting_Moving_obj_H-Robot_plots.ipynb`` cell 36).
- Torque: counts * 1e-6 → N·m. The legacy code never scaled torque; using the same NetFT
  counts-per-unit as force is an assumption made for this repo.
- Time ``t``: VICON header stamp, seconds since the first sample.
- Velocity: central differences (``numpy.gradient``) of the VICON position over a uniform time
  step equal to the recording's mean sample interval. The raw header stamps of the HH recordings
  jitter, which would turn into spurious speed spikes. Chosen for this repo; no filtering.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

# (source, demo, legacy folder, expected rows) — mapping confirmed by the owner,
# docs/legacy_inventory.md §11.1; row counts match paper Tables 2-3.
DEMOS: list[tuple[str, int, str, int]] = [
    ("HH", 1, "trail0_02_8", 10967),
    ("HH", 2, "trail1_02_8", 11707),
    ("HH", 3, "trail2_02_8", 10894),
    ("HH", 4, "trail4_Ali_02_8", 14604),
    ("HH", 5, "trail3_Ali_02_8", 7494),
    ("HR", 1, "human_robot_demo_18_Sep", 3770),
    ("HR", 2, "human_robot_demo_18_Sep_1", 5640),
    ("HR", 3, "human_robot_demo_18_Sep_2", 4596),
    ("HR", 4, "human_robot_demo_18_Sep_5", 4272),
    ("HR", 5, "human_robot_demo_18_Sep_3", 4780),
]

FT_FILE = "_slash_ft_comp_sync.csv"
VICON_FILE = "_slash_vicon_sync.csv"
# Column indices in the ROS CSV exports (the header repeats x/y/z, so read by position).
FT_COLS = {"secs": 4, "nsecs": 5, "Fx": 9, "Fy": 10, "Fz": 11, "Tx": 13, "Ty": 14, "Tz": 15}
VICON_COLS = {"secs": 4, "nsecs": 5, "x": 10, "y": 11, "z": 12}
COUNTS_PER_UNIT = 1e6  # NetFT counts per N (legacy) and per N·m (assumed)
SAMPLE_RATE_HZ = 50.0  # target rate of data/sample/, chosen for this repo

COLUMNS = [
    "t", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "x", "y", "z", "vx", "vy", "vz", "demo_id", "source",
]  # fmt: skip


def _read_columns(path: Path, cols: dict[str, int]) -> dict[str, np.ndarray]:
    with path.open(newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        rows = [[float(row[i]) for i in cols.values()] for row in reader]
    data = np.asarray(rows, dtype=np.float64)
    return {name: data[:, k] for k, name in enumerate(cols)}


def _stamp(secs: np.ndarray, nsecs: np.ndarray) -> np.ndarray:
    """Seconds since the first sample, computed without losing nanosecond precision."""
    return (secs - secs[0]) + (nsecs - nsecs[0]) * 1e-9


def convert_demo(folder: Path, source: str, demo: int, expected_rows: int) -> pd.DataFrame:
    """Read one demonstration folder and return the tidy table (SPEC §4 columns)."""
    ft = _read_columns(folder / FT_FILE, FT_COLS)
    vi = _read_columns(folder / VICON_FILE, VICON_COLS)
    n = len(vi["x"])
    if len(ft["Fx"]) != n or n != expected_rows:
        raise ValueError(
            f"{folder.name}: {len(ft['Fx'])} F/T rows and {n} VICON rows; expected "
            f"{expected_rows} of each."
        )
    t = _stamp(vi["secs"], vi["nsecs"])
    dt_mean = t[-1] / (n - 1)
    backwards = np.flatnonzero(np.diff(t) <= 0)
    if backwards.size and np.min(np.diff(t)) < -dt_mean:
        raise ValueError(f"{folder.name}: VICON stamps go back by more than one sample interval.")
    for i in backwards:  # header-stamp jitter; rows stay in recorded order
        print(f"note: {folder.name} row {i + 1}: stamp {t[i + 1] - t[i]:+.2e} s after previous")

    pos = np.column_stack([vi["x"], vi["y"], vi["z"]])
    vel = np.gradient(pos, dt_mean, axis=0)

    table = {"t": t}
    for name in ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz"):
        table[name] = ft[name] / COUNTS_PER_UNIT
    table.update({"x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2]})
    table.update({"vx": vel[:, 0], "vy": vel[:, 1], "vz": vel[:, 2]})
    df = pd.DataFrame(table)
    df["demo_id"] = np.int8(demo)
    df["source"] = source
    return df[COLUMNS]


def decimate(df: pd.DataFrame, rate_hz: float = SAMPLE_RATE_HZ) -> pd.DataFrame:
    """Keep every k-th row (mean rate about ``rate_hz``, no filtering); floats as float32."""
    mean_rate = (len(df) - 1) / df["t"].iloc[-1]
    step = max(1, round(mean_rate / rate_hz))
    small = df.iloc[::step].reset_index(drop=True)
    floats = small.select_dtypes("float64").columns
    return small.astype(dict.fromkeys(floats, "float32"))


def _inside_repo(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise SystemExit(f"Refusing to write outside the repository: {resolved}")
    return resolved


def main(argv: list[str] | None = None) -> int:
    """Convert all ten demos; print one line per written file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--legacy-dir",
        type=Path,
        default=Path(os.environ.get("WRF_LEGACY_DIR", REPO_ROOT / "old_files")),
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--no-sample", action="store_true", help="skip data/sample/")
    args = parser.parse_args(argv)

    data_dir = args.legacy_dir.expanduser() / "moving_object_with_robot" / "data"
    if not data_dir.is_dir():
        raise SystemExit(f"Legacy data folder not found: {data_dir}")
    out = _inside_repo(args.out_dir)
    (out / "processed").mkdir(parents=True, exist_ok=True)
    if not args.no_sample:
        (out / "sample").mkdir(parents=True, exist_ok=True)

    for source, demo, folder, rows in DEMOS:
        df = convert_demo(data_dir / folder, source, demo, rows)
        name = f"{source}_demo{demo}.parquet"
        targets = [("processed", df)]
        if not args.no_sample:
            targets.append(("sample", decimate(df)))
        for sub, frame in targets:
            path = out / sub / name
            frame.to_parquet(path, index=False, compression="zstd")
            print(f"{path.relative_to(REPO_ROOT)}: {len(frame)} rows, {path.stat().st_size} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
