"""Phase 0 triage helper: emit the per-file inventory table (markdown), read-only.

Every file under LEGACY_DIR gets one row: path, type, size, mtime, SHA-256 prefix, a short
description, the paper link and the proposed action. Descriptions come from the rules below,
which encode findings recorded in docs/legacy_inventory.md (evidence is given there).

Usage: python3 -I file_table.py LEGACY_DIR > table.md
"""

from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from pathlib import Path

# (path-substring, type, what, evidence, paper, action) -- first match wins.
RULES: list[tuple[str, str, str, str, str, str]] = [
    (
        "Models_Evaluation_RF_Stochastic_weighting.ipynb",
        "notebook",
        "Prototype of stochastic tree weighting (SGD on tree-prediction matrix + bias column). "
        "2017, Py2.7/GraphLab, ball-balance data (Rx/Ry/Rz targets)",
        "cells 4,10,29,33,34,39; data paths `trial_ali*_hc_31_10_16` (absent)",
        "§4.2 Eq. 7-8, Alg. 4.1 (method origin only)",
        "reference (method)",
    ),
    (
        "numpy-rnn-master/",
        "notebook/other",
        "Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim)",
        "README.md, LICENSE",
        "none",
        "ignore",
    ),
    (
        "_19_05_2020",
        "notebook",
        "EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / "
        "linear / RNN); no tree weighting; hard-coded SMTP password in helper cells",
        "cells 15-53 read `../data/tes*`; targets `disp_x/y/z`",
        "none (not WRF, not Tables 2-3 data)",
        "ignore; do not publish (credential)",
    ),
    (
        "Data_analysis-1",
        "notebook",
        "Mar 2017 'moving object with robot' analysis: linear GD VICON pose <-> F/T, RF CV grid "
        "helper; contains hard-coded SMTP password (cells 4-5)",
        "reads `../data/trail5|6|7_15_3_17|9_15_3_17|1_17_3_17_small` (absent)",
        "possibly pre-study for §5 (unconfirmed)",
        "ignore; do not publish (credential)",
    ),
    (
        "Data_analysis-checkpoint.ipynb",
        "notebook (autosave)",
        "Jupyter autosave of Data_analysis.ipynb (same code)",
        "code diff empty",
        "see twin",
        "ignore; do not publish (credential)",
    ),
    (
        "Data_analysis.ipynb",
        "notebook",
        "Feb 2017 VICON-vs-robot-base frame calibration (linear GD); SMTP password in helpers",
        "reads `../data/VICON_VS_ROBOTbase_trial0_{LW,SWS}_24_02_17` (absent)",
        "possibly Fig. 7 frames (unconfirmed)",
        "ignore; do not publish (credential)",
    ),
    (
        "RMSE_vs_features",
        "figure (SVG, no ext.)",
        "RMSE-vs-feature-set plot (RF / LR / boosted tree) from 2020 EMG study",
        "`file` = SVG",
        "none",
        "ignore",
    ),
    (
        "axis model f",
        "figure",
        "Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4",
        "saved by *_19_05_2020-RF.ipynb cells 60+",
        "none",
        "ignore",
    ),
    (
        "_lr_test.tif",
        "figure",
        "Linear-model test plots from 2017 notebooks",
        "savefig in Data_analysis* cells 35-38",
        "none",
        "ignore",
    ),
    (
        "filtered_data.csv",
        "data (derived)",
        "tes0 after notebook filtering/normalisation (cm units, EMG z-scored)",
        "first-row Fx matches tes0; written by *-LR.ipynb",
        "none",
        "ignore",
    ),
    (
        "sf_train_data.csv",
        "data (derived)",
        "Identical to filtered_data.csv (tes0)",
        "same SHA-256",
        "none",
        "ignore",
    ),
    (
        "sf_test_data.csv",
        "data (derived)",
        "tes1 after the same filtering",
        "first-row Fx matches tes1; written by *-RF.ipynb",
        "none",
        "ignore",
    ),
    (
        "bag2csv.py",
        "script (third-party)",
        "rosbag -> CSV per topic; Nick Speal, McGill 2013; Python 2",
        "header docstring",
        "none",
        "reference (conversion provenance)",
    ),
    (
        "comanipulation/data/tes",
        "data",
        "Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; "
        "no robot topics",
        "bag topics; ~100 Hz; 2.7-17 s each",
        "none matched (see fingerprint table)",
        "ignore unless owner says otherwise",
    ),
    (
        "ur10_comanipulation(2)/models/features1_RNN",
        "model (Keras pickle)",
        "RNN models, features1 (F/T+EMG)",
        "pickle header `keras.engine`",
        "none",
        "ignore; never ship",
    ),
    (
        "ur10_comanipulation(2)/models/LR_",
        "model (sklearn 0.20.4)",
        "LinearRegression, 4 reps x 3 axes",
        "byte scan: class, `_sklearn_version`",
        "none",
        "ignore; never ship",
    ),
    (
        "ur10_comanipulation(2)/models/RF_",
        "model (sklearn 0.20.4)",
        "RandomForestRegressor, n_estimators=150, n_features_=11 (F/T+EMG+lagged disp)",
        "byte scan of pickle fields",
        "none",
        "ignore; never ship",
    ),
    (
        "ur10_comanipulation(2)/data/",
        "data (derived)",
        "tes4 (3 Mar 2020 recording) with derived speed/disp and model predictions",
        "rosbag timestamps and forces identical to tes4",
        "none",
        "ignore",
    ),
    (
        "ur10_comanipulation(2)/scripts/",
        "script (ROS 1, rospy)",
        "UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021)",
        "imports moveit_commander; UR DH params; replays data_set4 predictions",
        "none",
        "ignore (out of scope)",
    ),
    (
        "ur10_comanipulation(2)/",
        "ROS config / mesh / build",
        "UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake)",
        "package.xml `ur10_comanipulation`",
        "none",
        "ignore (out of scope)",
    ),
    (
        "coman_moveit_config/",
        "ROS config (MoveIt)",
        "MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020)",
        'SRDF `<robot name="ur10_comanipulation">`',
        "none",
        "ignore (out of scope)",
    ),
]

CHECKPOINT_NOTE = " (Jupyter autosave)"


def classify(rel: str) -> tuple[str, str, str, str, str]:
    for key, typ, what, ev, paper, action in RULES:
        if key in rel:
            if ".ipynb_checkpoints/" in rel and "autosave" not in typ:
                typ += CHECKPOINT_NOTE
            if rel.endswith(".bag") and "/tes" in rel:
                typ, what = "data (rosbag)", "Raw rosbag of the recording (CSV exports alongside)"
            return typ, what, ev, paper, action
    return "other", "UNCLASSIFIED", "", "", "check"


def main(root: Path) -> None:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    seen: dict[str, str] = {}
    print(
        "| # | Path (relative to `$WRF_LEGACY_DIR`) | Type | Size | Modified | SHA-256 (12) "
        "| What it is | Evidence | Paper section/figure | Action |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for i, p in enumerate(files, 1):
        rel = str(p.relative_to(root))
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        typ, what, ev, paper, action = classify(rel)
        if h in seen:
            what = f"Duplicate of `{seen[h]}`"
            action = "ignore (duplicate)" + ("; credential" if "credential" in action else "")
        else:
            seen[h] = rel
        st = p.stat()
        size = f"{st.st_size / 1024:.0f} KiB" if st.st_size >= 1024 else f"{st.st_size} B"
        mt = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")
        cells = [str(i), f"`{rel}`", typ, size, mt, f"`{h[:12]}`", what, ev, paper, action]
        print("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
