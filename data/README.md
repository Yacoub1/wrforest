# Co-manipulation demonstrations (use-case data)

Ten demonstrations of two people, or a person and a robot, carrying an object together. They were
recorded for, and used in:

> A. Al-Yacoub, Y.C. Zhao, W. Eaton, Y.M. Goh, N. Lohse. *Improving human robot collaboration
> through Force/Torque based learning for object manipulation.* Robotics and Computer-Integrated
> Manufacturing 69 (2021) 102111. https://doi.org/10.1016/j.rcim.2020.102111

In this repository they illustrate **one** use of `wrforest`: learning a map from the force/torque
applied to an object to the object's velocity. The library itself is application-independent.

## Files

| Path | Content | In git |
|---|---|---|
| `sample/{HH,HR}_demo{1..5}.parquet` | every demo decimated to ≈ 50 Hz (every 4th HH row, every 2nd HR row), float32; 1.8 MB in total | yes |
| `processed/{HH,HR}_demo{1..5}.parquet` | every demo at full rate, float64; 9.5 MB in total | yes |

Regenerate both from the legacy recordings with:

```bash
poetry run python notebooks/_support/convert_legacy.py   # reads $WRF_LEGACY_DIR (default ./old_files)
```

The script only reads the legacy folder, writes only inside this repository, and gives byte-identical
files when run again.

## Columns

| Column | Unit | Meaning |
|---|---|---|
| `t` | s | VICON header stamp, relative to the first sample |
| `Fx`, `Fy`, `Fz` | N | compensated force on the object, F/T sensor frame |
| `Tx`, `Ty`, `Tz` | N·m | compensated torque, F/T sensor frame |
| `x`, `y`, `z` | m | position of the tracked board (`vicon/board/board`) in the VICON `/world` frame |
| `vx`, `vy`, `vz` | m/s | velocity of the board, VICON `/world` frame (see below) |
| `demo_id` | – | 1–5 |
| `source` | – | `HH` (human–human) or `HR` (human–robot) |

## Demonstrations

| Demo | Legacy folder | Rows | Duration | Rate | Recorded |
|---|---|---|---|---|---|
| HH 1 | `trail0_02_8` | 10,967 | 54.9 s | 199.8 Hz | 2017-08-02 |
| HH 2 | `trail1_02_8` | 11,707 | 58.6 s | 199.8 Hz | 2017-08-02 |
| HH 3 | `trail2_02_8` | 10,894 | 54.5 s | 199.7 Hz | 2017-08-02 |
| HH 4 | `trail4_Ali_02_8` | 14,604 | 73.1 s | 199.8 Hz | 2017-08-02 |
| HH 5 | `trail3_Ali_02_8` | 7,494 | 37.5 s | 199.9 Hz | 2017-08-02 |
| HR 1 | `human_robot_demo_18_Sep` | 3,770 | 37.7 s | 100.0 Hz | 2017-09-18 |
| HR 2 | `human_robot_demo_18_Sep_1` | 5,640 | 56.4 s | 100.0 Hz | 2017-09-18 |
| HR 3 | `human_robot_demo_18_Sep_2` | 4,596 | 46.0 s | 100.0 Hz | 2017-09-18 |
| HR 4 | `human_robot_demo_18_Sep_5` | 4,272 | 42.7 s | 100.0 Hz | 2017-09-18 |
| HR 5 | `human_robot_demo_18_Sep_3` | 4,780 | 47.8 s | 100.0 Hz | 2017-09-18 |

Rate = (rows − 1) / duration from the VICON stamps. The mapping from paper demo to folder was
confirmed by the owner. The row counts match the paper's Tables 2–3. The HR demos used a Motoman
SDA10D dual-arm robot. The legacy folder `human_robot_demo_18_Sep_4` was recorded in the same session
but is not used, by the paper or here. Full provenance is in `docs/legacy_inventory.md` §11.

The paper splits each source by demonstration (§5.2): demo 1 grows the trees, the weights are fitted
on a different demo, and demo 5 is never seen during training. Do not split these files by random
rows, because consecutive samples are strongly correlated.

## How the files were made

Source: the ROS-bag exports `_slash_ft_comp_sync.csv` and `_slash_vicon_sync.csv` in each legacy
folder. The two files of a demo have the same number of rows, already paired by the original
recording pipeline; the pairing is kept as is. The F/T and VICON header stamps of the same row
differ by a median of 10 ms (HH) and 16 ms (HR).

- **Force:** compensated Net F/T counts × 10⁻⁶ → N. Source: the legacy notebooks
  (`Models_Evaluation_RF_Stochastic_weighting_Moving_obj_H-Robot_plots.ipynb` cell 36).
  "Compensated" means the payload/gravity compensation of the original ROS setup was already
  applied (the paper's internal force compensation, ref. [33]).
- **Torque:** counts × 10⁻⁶ → N·m. *Assumption made for this repo:* the legacy code never scaled
  torque. The same counts-per-unit as force gives peak torques of 5–8 N·m (HH) and 14–20 N·m (HR),
  which is plausible for these forces.
- **Velocity:** central differences (`numpy.gradient`) of the position over a uniform step equal to
  the demo's mean sample interval. *Chosen for this repo; no filtering.* The HH header stamps jitter
  (1st–99th percentile interval 2.7–7.3 ms around 5 ms), and dividing by those raw intervals gives
  spurious speed spikes up to 2.6 m/s. With the mean interval, the peak speed is 0.28–0.66 m/s
  (HH) and 0.12–0.17 m/s (HR). HH 4 has one stamp 0.19 ms earlier than its predecessor
  (row 8,961); its position is in sequence, so the row order is kept.
- The sign is physical (v = dx/dt). The legacy notebooks used `X[i−1] − X[i]` in mm per sample,
  the opposite sign.

**Paper statistics.** Tables 2–3 of the paper use legacy definitions (see
`docs/legacy_inventory.md` §11.2). "Max force" is the norm of the per-axis maxima, not the largest
force norm. "Max speed" divides per-sample displacement by a fixed 0.04 s. Recomputed from these
files with those definitions, the max force matches the paper exactly. The board speeds above are
the physical values and differ from the paper's "max speed" column.

## Frames

Forces and torques are in the F/T sensor frame (ROS `frame_id` `compensated_force`). Positions and
velocities are in the VICON `/world` frame. The transform between these frames is **not** in the
recordings (paper Fig. 7 shows the setup). As in the paper, a model learns the map from
sensor-frame wrench to world-frame velocity directly.

## Rights and licence

The data was collected at Loughborough University under EPSRC DigiTOP (EP/R032718/1). The owner
approved publishing it with this repository on 2026-12-21 (SPEC §7). The data is licensed under
**CC BY 4.0** (owner's choice, 2026-12-21; see `LICENSE.md` in this folder): reuse it freely, citing
the paper above. The MIT licence in the repository's `LICENSE` covers the code.
