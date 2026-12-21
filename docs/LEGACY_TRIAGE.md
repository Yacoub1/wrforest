# LEGACY_TRIAGE — identify the old PhD files

Goal: a complete map of `$WRF_LEGACY_DIR` (default `~/Documents/WRF_regression/old_files`) written to
`docs/legacy_inventory.md`, **before any library code is written**. Read-only: list, open, hash,
parse. Never edit, move, delete or execute legacy code with side effects (no `roslaunch`, no robot
connections, no scripts that write files).

## What the owner showed (Dec 2026)

```
old_files/
├── comanipulation/            # likely the paper's analysis
│   ├── data/        16 items  (modified Aug 2020)
│   └── Notebooks/   42 items  (modified Apr 2023)
└── ur10_comanipulation(2)/    # ROS 1 catkin package for a UR10 — NOT the paper's experiment
    ├── data/     3 items   ├── include/ 1   ├── launch/ 2   ├── meshes/ 2
    ├── models/  20 items   ├── rviz/    1   ├── scripts/ 11 ├── src/ 0
    └── urdf/     3 items   (all Dec 2020)
```

**Fact (confirmed by the owner):** all experiments in the paper — demonstrations, validation
trials, straight-line tests — were done on the **Motoman SDA10D** only. Nothing from
`ur10_comanipulation(2)` may be presented as the paper's setup, data, models or deployment.

Hypotheses to confirm or reject (each needs evidence in the inventory):
- **H1** `comanipulation/data` holds the 10 demonstrations (5 HH + 5 HR) and maybe validation trials.
- **H2** `comanipulation/Notebooks` holds the training/evaluation behind paper Figs. 12–14.
- **H3** `ur10_comanipulation(2)` is a separate, later effort (UR10 port or simulation). Inventory it
  briefly (what it is, which data/models it uses), mark it "not part of the paper", and default its
  action to *ignore*. Only port something from it (e.g. a generic utility) with the owner's OK.
- **H4** `ur10_comanipulation(2)/models` (20 files) are pickled models. Check whether they were
  trained on the Motoman demonstrations or on UR10 data; either way they are not the paper's
  models and are not shipped.
- **H5** Motoman deployment code (ROS-Industrial Indigo node, PI loop, IFC) may live elsewhere or
  not at all in `old_files`. If not found, record it as missing; do not substitute UR10 code.

## Fingerprints from the paper

Match data files to demonstrations with paper Tables 2–3. Row counts may differ by a few rows
(header, trimming); "max force" may be a vector norm or a single component, so check both.

| Source | Demo | Samples | Max force [N] | Max speed [m/s] |
|---|---|---|---|---|
| HH | 1 | 10,967 | 81.39 | 0.134 |
| HH | 2 | 11,707 | 70.25 | 0.126 |
| HH | 3 | 10,894 | 72.18 | 0.139 |
| HH | 4 | 14,604 | 76.39 | 0.06 |
| HH | 5 | 7,494 | 74.96 | 0.066 |
| HR | 1 | 3,770 | 211.00 | 0.060 |
| HR | 2 | 5,640 | 275.77 | 0.061 |
| HR | 3 | 4,596 | 235.81 | 0.061 |
| HR | 4 | 4,272 | 294.97 | 0.061 |
| HR | 5 | 4,780 | 273.67 | 0.061 |

Other identifying features:
- Each demonstration has 6 motions (±x, ±y, ±z, random order) and returns to the origin (§5.2).
- HR speed is capped near 0.06 m/s by a safety limit; HH is not.
- Validation trials: 32 (4 models × 2 tasks × 2 operators × 2 attempts), plus straight-line trials
  along x, y, z (§6.2–6.3). Average interaction force roughly 14–55 N, task time roughly 24–37 s for
  co-manipulation.
- Co-assembly gain switching at 20 mm in XY; PI gains 41.0/0.5 (gross), 2.5/0.0 (fine), Table 1.
  Search scripts for these numbers.
- Paper-setup keywords: `SDA10D`, `motoman`, `vicon`, `schunk`, `FTD-Delta`.
  Out-of-scope keywords (flag, don't port): `ur10`, `ur_driver`, `ur_description`.

## Procedure

1. **List everything** recursively with size, mtime, extension and SHA-256 (dedup check).
2. **Classify each file:** data (csv/txt/bag/npy/mat/pkl-of-arrays), model (pkl/joblib/sav),
   notebook, script, ROS config (launch/urdf/rviz/yaml), mesh, other.
3. **Data files:** read headers and shapes only; compute row count, max |F| (norm and per-axis),
   max |v|; match against the fingerprint table. Record column names, apparent units and sample rate
   (from timestamps).
4. **Notebooks:** read without executing (`nbformat`). For each, record imports, which data files it
   reads, hyperparameters (`n_estimators`, `max_features`, `min_samples_leaf`, learning rate, epochs,
   threshold, weight init), and whether its outputs match a paper figure. Find **the** WRF
   weight-fitting implementation and quote it (path + cell).
5. **ROS code:** for any Motoman code found, record node names, topics, rate, which model files are
   loaded, how IFC and the PI loop are done. For the UR10 package, a short summary is enough
   (purpose, robot, data/models referenced); it is out of scope.
6. **Model files:** don't unpickle in the project env. If needed, inspect in a throwaway venv with
   the scikit-learn version guessed from the 2020 environment; record type, n_estimators, n_features.
7. **Write `docs/legacy_inventory.md`:**

| Path | Type | What it is | Evidence | Paper section/figure | Action (port / reference / ignore) |
|---|---|---|---|---|---|

   followed by: hypotheses H1–H5 confirmed/rejected, a "Parameters recovered" table
   (name, value, source path:line), and "Open questions for the owner".
8. **Stop and ask the owner to confirm the mapping** before Phase 1 of `PLAN.md`.
