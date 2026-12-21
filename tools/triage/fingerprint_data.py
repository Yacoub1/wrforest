"""Phase 0 triage helper: fingerprint legacy data files against paper Tables 2-3, read-only.

Stdlib + numpy only. Opens CSVs for reading; writes nothing except to stdout.
Columns are addressed by position because rostopic CSV exports repeat names (x, y, z twice).

Speed is computed from VICON translation (metres) by finite differences over the message header
stamp. Raw differences on 100 Hz motion-capture data are noisy, so a smoothed speed is also
reported: centred moving average of 10 samples (~0.1 s) on positions before differencing.
That window is chosen for this triage only, not taken from the paper or legacy code.

Usage: python3 -I fingerprint_data.py LEGACY_DIR
"""

from __future__ import annotations

import contextlib
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SMOOTH = 10  # samples; triage choice, see module docstring


def read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def col(rows: list[list[str]], i: int) -> np.ndarray:
    out = np.full(len(rows), np.nan)
    for k, r in enumerate(rows):
        with contextlib.suppress(IndexError, ValueError):
            out[k] = float(r[i])
    return out


def stamp(rows: list[list[str]]) -> np.ndarray:
    return col(rows, 4) + col(rows, 5) * 1e-9  # header.stamp secs + nsecs


def force_stats(rows: list[list[str]], ix: int = 9) -> dict[str, float]:
    f = np.column_stack([col(rows, ix + k) for k in range(3)])
    t = np.column_stack([col(rows, ix + 4 + k) for k in range(3)])
    return {
        "Fnorm": float(np.nanmax(np.linalg.norm(f, axis=1))),
        "Fx": float(np.nanmax(np.abs(f[:, 0]))),
        "Fy": float(np.nanmax(np.abs(f[:, 1]))),
        "Fz": float(np.nanmax(np.abs(f[:, 2]))),
        "Tnorm": float(np.nanmax(np.linalg.norm(t, axis=1))),
    }


def speed_stats(p: np.ndarray, ts: np.ndarray) -> dict[str, float]:
    dt = np.diff(ts)
    ok = dt > 0
    v_raw = np.linalg.norm(np.diff(p, axis=0), axis=1)[ok] / dt[ok]
    kernel = np.ones(SMOOTH) / SMOOTH
    ps = np.column_stack([np.convolve(p[:, k], kernel, mode="valid") for k in range(3)])
    tsv = np.convolve(ts, kernel, mode="valid")
    dts = np.diff(tsv)
    oks = dts > 0
    v_s = np.linalg.norm(np.diff(ps, axis=0), axis=1)[oks] / dts[oks]
    vax = np.abs(np.diff(ps, axis=0))[oks] / dts[oks][:, None]
    return {
        "v_raw": float(np.max(v_raw)),
        "v_smooth": float(np.max(v_s)),
        "vx": float(vax[:, 0].max()),
        "vy": float(vax[:, 1].max()),
        "vz": float(vax[:, 2].max()),
        "start_end_m": float(np.linalg.norm(p[-1] - p[0])),
        "path_extent_m": float(np.max(np.ptp(p, axis=0))),
    }


def rate(ts: np.ndarray) -> tuple[float, float]:
    dt = np.diff(ts)
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)), float(ts[-1] - ts[0])


def utc(sec: float) -> str:
    return datetime.fromtimestamp(sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def tes_folders(legacy: Path) -> None:
    data = legacy / "comanipulation" / "data"
    for d in sorted(p for p in data.iterdir() if p.is_dir() and p.name.startswith("tes")):
        print(f"\n=== {d.relative_to(legacy)}")
        for name in [
            "_slash_ft_msgs_sync.csv",
            "_slash_ft_sensor_slash_netft_data.csv",
            "_slash_Vicon_pose_sync.csv",
            "_slash_vicon_slash_comm_load_slash_comm_load.csv",
            "_slash_muscle_eg_synch.csv",
        ]:
            _, rows = read_rows(d / name)
            ts = stamp(rows)
            hz, dur = rate(ts)
            line = f"  {name:52s} rows={len(rows):6d}  rate={hz:7.1f} Hz  dur={dur:6.1f} s"
            line += f"  start={utc(ts[0])}"
            print(line)
            if "ft_" in name:
                s = force_stats(rows)
                print("      " + "  ".join(f"{k}={v:.2f}" for k, v in s.items()))
            if "icon" in name:
                p = np.column_stack([col(rows, 10 + k) for k in range(3)])
                s = speed_stats(p, ts)
                print("      " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))


def derived_csvs(legacy: Path) -> None:
    files = [
        "comanipulation/data/filtered_data.csv",
        "comanipulation/Notebooks/sf_test_data.csv",
        "ur10_comanipulation(2)/data/data_set4_SDdata21Aug2020.csv",
        "ur10_comanipulation(2)/data/data_set4_SDdata_MathModelUpdated.csv",
        "ur10_comanipulation(2)/data/data_set4_validationset.csv",
    ]
    for rel in files:
        header, rows = read_rows(legacy / rel)
        idx = {h: i for i, h in reversed(list(enumerate(header)))}  # first occurrence wins
        f = np.column_stack([col(rows, idx[c]) for c in ("Fx", "Fy", "Fz")])
        print(f"\n=== {rel}\n  rows={len(rows)} cols={len(header)}")
        print(
            f"  Fnorm={np.nanmax(np.linalg.norm(f, axis=1)):.2f}  per-axis max|F|="
            + ", ".join(f"{np.nanmax(np.abs(f[:, k])):.2f}" for k in range(3))
        )
        print(f"  first row Fx,Fy,Fz = {f[0]}")
        if "rosbagTimestamp" in idx:
            ts = col(rows, idx["rosbagTimestamp"]) * 1e-9
            print(f"  rosbag time {utc(ts[0])} .. {utc(ts[-1])}  ({ts[-1] - ts[0]:.1f} s)")
        if "speed_x" in idx:
            v = np.column_stack([col(rows, idx[c]) for c in ("speed_x", "speed_y", "speed_z")])
            print(
                f"  speed cols: max|v|={np.nanmax(np.linalg.norm(v, axis=1)):.3f}  "
                f"per-axis max={np.nanmax(np.abs(v), axis=0)}  (units unknown)"
            )
        for c in ("x.v", "y.v", "z.v"):
            if c in idx:
                x = col(rows, idx[c])
                print(f"  {c}: min={np.nanmin(x):.3f} max={np.nanmax(x):.3f}")


def match_first_rows(legacy: Path) -> None:
    """Which tes folder does each derived CSV start from? Compare first-row Fx with ft_msgs_sync."""
    data = legacy / "comanipulation" / "data"
    fx0 = {}
    for d in sorted(p for p in data.iterdir() if p.is_dir() and p.name.startswith("tes")):
        _, rows = read_rows(d / "_slash_ft_msgs_sync.csv")
        fx0[d.name] = col(rows, 9)[:5]
        ts = col(rows, 0)
        fx0[d.name + "_t"] = ts[[0, -1]] * 1e-9
    print("\n=== tes first Fx values and rosbag time span")
    for k, v in fx0.items():
        if k.endswith("_t"):
            print(f"  {k[:-2]}: {utc(v[0])} .. {utc(v[1])}")
        else:
            print(f"  {k}: {np.round(v, 4)}")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    tes_folders(root)
    derived_csvs(root)
    match_first_rows(root)
