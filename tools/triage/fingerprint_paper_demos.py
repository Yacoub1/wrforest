"""Fingerprint candidate paper demonstrations (Tables 2-3) on the external drive.

Read-only: opens CSVs exported from rosbags, never writes next to them.

Usage:
    python3 -I tools/triage/fingerprint_paper_demos.py "<.../moving_object_with_robot/data>"

Assumptions (triage choices, not from the paper):
- `_slash_ft_comp_sync.csv`: force x,y,z at column indices 9,10,11; torque 13,14,15.
  Values are raw NetFT counts; divided by COUNTS_PER_N (NetFT default 1e6 counts/N).
- `_slash_vicon_sync.csv`: header stamp secs/nsecs at 4/5, translation x,y,z at 10,11,12 [m].
- Speed: finite difference of translation over header-stamp dt, reported raw and after a
  centred moving average of MA samples on position.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

COUNTS_PER_N = 1e6
MA = 10

DEMOS = [
    ("HH1", "trail0_02_8", 10967, 81.39, 0.134),
    ("HH2", "trail1_02_8", 11707, 70.25, 0.126),
    ("HH3", "trail2_02_8", 10894, 72.18, 0.139),
    ("HH4", "trail4_Ali_02_8", 14604, 76.39, 0.06),
    ("HH5", "trail3_Ali_02_8", 7494, 74.96, 0.066),
    ("HR1", "human_robot_demo_18_Sep", 3770, 211.00, 0.060),
    ("HR2", "human_robot_demo_18_Sep_1", 5640, 275.77, 0.061),
    ("HR3", "human_robot_demo_18_Sep_2", 4596, 235.81, 0.061),
    ("HR4", "human_robot_demo_18_Sep_5", 4272, 294.97, 0.061),
    ("HR5", "human_robot_demo_18_Sep_3", 4780, 273.67, 0.061),
    ("(unused?)", "human_robot_demo_18_Sep_4", None, None, None),
]


def read_cols(path: Path, cols: list[int]) -> np.ndarray:
    rows = []
    with path.open(newline="") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            rows.append([float(row[c]) for c in cols])
    return np.asarray(rows)


def speed(xyz: np.ndarray, t: np.ndarray, ma: int) -> float:
    if ma > 1:
        k = np.ones(ma) / ma
        xyz = np.column_stack([np.convolve(xyz[:, i], k, mode="valid") for i in range(3)])
        t = np.convolve(t, k, mode="valid")
    dt = np.diff(t)
    ok = dt > 0
    v = np.linalg.norm(np.diff(xyz, axis=0)[ok], axis=1) / dt[ok]
    return float(v.max())


def legacy_replace_average(col: np.ndarray, th: float) -> np.ndarray:
    """Faithful re-implementation of the legacy outlier filter `replace_average(..., th=...)`.

    Source: ROS_WS1/ROSbags/moving_object_with_robot/notebooks/
    Models_Evaluation_RF_Stochastic_weighting_Moving_obj_H-Robot_plots.ipynb (same helper as
    ..._H-Human.ipynb cell 20). Quirks kept on purpose: 7 neighbours divided by 6, comparison
    against the original value, in-place progressive replacement, zero padding at the end.
    """
    n = len(col)
    d = np.zeros(n + 4)
    d[:n] = col
    for i in range(3, n):
        mean = (d[i - 3] + d[i - 1] + d[i - 2] + d[i + 1] + d[i + 2] + d[i + 3] + d[i + 4]) / 6
        if abs(mean - col[i]) >= th:
            d[i] = mean
    return d[:n]


def legacy_table_stats(ft: np.ndarray, pos: np.ndarray) -> tuple[float, float]:
    """Table 2-3 definitions from legacy `get_trails_info` (H-Robot_plots.ipynb cell 36).

    Max force = sqrt(max(Fx)^2 + max(Fy)^2 + max(Fz)^2), signed maxima, counts * 1e-6.
    Max speed = sqrt(max(dX)^2 + max(dY)^2 + max(dZ)^2) / 0.04, with dX[i] = X[i-1] - X[i]
    (dX[0] = 0) after legacy_replace_average(th=1e-5).
    """
    fmax = ft.max(axis=0)
    f_res = float(np.sqrt((fmax**2).sum()))
    disp = np.zeros_like(pos)
    disp[1:] = pos[:-1] - pos[1:]
    disp = np.column_stack([legacy_replace_average(disp[:, k], 1e-5) for k in range(3)])
    dmax = disp.max(axis=0) / 0.04
    return f_res, float(np.sqrt((dmax**2).sum()))


def main(root: Path) -> None:
    print(
        "| Paper | Folder | Max force paper | Max force legacy def | Max speed paper "
        "| Max speed legacy def |"
    )
    print("|---|---|---|---|---|---|")
    for tag, folder, _n, f_p, v_p in DEMOS:
        d = root / folder
        ft = read_cols(d / "_slash_ft_comp_sync.csv", [9, 10, 11]) / COUNTS_PER_N
        pos = read_cols(d / "_slash_vicon_sync.csv", [10, 11, 12])
        f_res, v_res = legacy_table_stats(ft, pos)
        print(f"| {tag} | `{folder}` | {f_p} | {f_res:.2f} | {v_p} | {v_res:.3f} |")
    print()
    main_raw(root)


def main_raw(root: Path) -> None:
    print(
        "| Paper | Folder | Rows (paper) | Rows | Max ‖F‖ N (paper) | Max ‖F‖ | max|Fx| | max|Fy| "
        "| max|Fz| | Max ‖F−F₀‖ | Max speed (paper) | Max speed raw | Max speed MA10 | Rate Hz |"
    )
    print("|" + "---|" * 14)
    for tag, folder, n_p, f_p, v_p in DEMOS:
        d = root / folder
        ft = read_cols(d / "_slash_ft_comp_sync.csv", [9, 10, 11]) / COUNTS_PER_N
        vi = read_cols(d / "_slash_vicon_sync.csv", [4, 5, 10, 11, 12])
        t = vi[:, 0] + vi[:, 1] * 1e-9
        fn = np.linalg.norm(ft, axis=1)
        f0 = np.linalg.norm(ft - ft[:50].mean(axis=0), axis=1)
        rate = (len(t) - 1) / (t[-1] - t[0])
        print(
            f"| {tag} | `{folder}` | {n_p} | {len(ft)} | {f_p} | {fn.max():.2f} "
            f"| {np.abs(ft[:, 0]).max():.2f} | {np.abs(ft[:, 1]).max():.2f} "
            f"| {np.abs(ft[:, 2]).max():.2f} | {f0.max():.2f} | {v_p} "
            f"| {speed(vi[:, 2:], t, 1):.3f} | {speed(vi[:, 2:], t, MA):.3f} | {rate:.1f} |"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
