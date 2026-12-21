# Legacy inventory (Phase 0)

Status: 2026-12-21. **The paper's 10 demonstrations and its analysis notebooks were found on
the owner's external drive (§11).** Rows, max force and max speed all match Tables 2–3 exactly.
§11 supersedes the "not found" conclusions in §1, §3.2, §6 and §7 (Q2–Q4). Mapping **confirmed** by the owner;
decisions in §11.7. Phase 0 **complete** (copied folder tabulated in §11.9); Phase 1 started 2026-12-21.

Scope: every file under `$WRF_LEGACY_DIR` = `~/Documents/WRF_regression/old_files`, which holds
221 files in 3 top-level folders. Access was read-only throughout: files were listed, hashed,
opened and parsed, and nothing in the folder was executed, edited, moved or unpickled. Notebooks
were parsed as JSON with the Python stdlib, without executing them. `nbformat` is not installed
in the system Python, and the task forbids Poetry commands in Phase 0. Pickled models were
inspected only by scanning their raw bytes for class names and field values. Helper scripts are
in `tools/triage/`:

| Script | Purpose |
|---|---|
| `tools/triage/dump_notebooks.py` | Dump every notebook's cells and text outputs, indexed by cell |
| `tools/triage/fingerprint_data.py` | Rows, rates, max force and max speed for each data file |
| `tools/triage/file_table.py` | Generates the per-file table in §8 |
| `tools/triage/fingerprint_paper_demos.py` | Tables 2–3 fingerprints for the drive data, using the legacy definitions (§11.2) |

Cell numbers below (`path:cell N`) are **0-based positions** in the notebook's `cells` list.

---

## 1. Bottom line

1. **The paper's 10 demonstrations (5 HH + 5 HR) are not in `old_files`.** No data file matches
   Tables 2–3 on samples, max force or max speed. The validation trials (32 runs plus the
   straight-line tests) are also missing.
2. **`comanipulation/data`** holds a single recording session from **3 Mar 2020**: six short
   recordings (`tes0`–`tes5`, 2.7–17 s each) with an F/T sensor, VICON tracking of the load and
   **EMG**, and no robot topics. Five notebooks dated May–Jun 2020 use them for an EMG + F/T →
   displacement study. That study is not WRF and not the paper's dataset.
3. **The only tree-weighting code** is a 2017 prototype:
   `comanipulation/Notebooks/Models_Evaluation_RF_Stochastic_weighting.ipynb`. It is written in
   Python 2.7 with GraphLab and runs on ball-balancing data (folders absent). It is the
   methodological ancestor of Algorithm 4.1 (quoted in §4), but it is **not** the code that
   produced paper Figs. 12–14.
4. **No Motoman SDA10D code**: no ROS-Industrial node, no PI loop with Table 1 gains, no IFC.
   The keywords `SDA10D`, `motoman`, `schunk` and `FTD-Delta` appear nowhere in `old_files`.
5. **`ur10_comanipulation(2)`** and **`coman_moveit_config`** belong to a separate UR10/UR5
   MoveIt effort from Dec 2020 to Jan 2021, and are out of scope. Its "data" is a derived copy of
   `tes4`, and its models were trained on the 2020 F/T + EMG features. `coman_moveit_config` was
   not in the owner's listing.
6. **Security:** 17 notebooks contain a **hard-coded Gmail SMTP password** in their e-mail helper
   cells (`send_end_indecation`, `send_result_attached_model`). It is redacted here. None of these
   notebooks may be published as they are, and the password should be rotated (see §7, Q1).

---

## 2. What the folders are

| Folder | Content | Dates | Robot / sensors | Relation to paper |
|---|---|---|---|---|
| `comanipulation/data/` | `tes0`–`tes5`: rosbags plus CSV export per topic; `bag2csv.py` (third-party); `filtered_data.csv` (derived from tes0) | recorded 2020-03-03 17:34–17:43 UTC | ATI NetFT F/T (`/ft_sensor/netft_data`, "NetFT RDT Driver" in `/diagnostics`), VICON object `comm_load`, EMG (`/muscle_eg_*`). **No robot topics.** | None found |
| `comanipulation/Notebooks/` | 17 notebooks + 7 autosaves; numpy-rnn tutorial (third-party); figures; derived CSVs | code from Feb 2017 to Jun 2020; two files re-saved Apr 2023 with no new code | — | Only the 2017 stochastic-weighting prototype is related (method origin) |
| `ur10_comanipulation(2)/` | ROS 1 catkin package: UR10 URDF, MoveIt scripts, PID test, 20 pickled models, 3 CSVs | Dec 2020–Jan 2021 | UR10/UR5 (sim, `ur_gazebo`) | **Out of scope** |
| `coman_moveit_config/` (not in owner's listing) | MoveIt Setup Assistant package for robot `ur10_comanipulation` | Dec 2020 | UR10 | **Out of scope** |

Duplicates (same SHA-256): each `tesN.bag` exists 2–4 times (`data/tesN.bag`,
`data/tesN/tesN.bag`, plus `(copy)` for tes0). `filtered_data.csv` appears 3 times (also as
`Notebooks/filtered_data.csv` and `Notebooks/sf_train_data.csv`). Two notebooks equal their
autosaves, and the two `ur10_tool.stl` meshes are identical. See the per-file table (§8).

---

## 3. Data fingerprints vs. paper Tables 2–3

How the values were computed (`tools/triage/fingerprint_data.py`):

- **Rows** are data rows of the synchronised F/T topic `/ft_msgs_sync`, which every notebook
  reads. Raw `/ft_sensor/netft_data` row counts are given in brackets.
- **Max |F|** is taken over the synchronised F/T force (N). The raw topic gives identical maxima.
- **Max speed** is computed from VICON `comm_load` translation (m) differentiated over header
  stamps. Positions are first smoothed with a 10-sample (≈0.1 s) centred moving average. That
  window was **chosen for this triage, not from the paper**; raw maxima are within 3 % except
  where noted.
- Sample rates: F/T ≈ 101 Hz, VICON ≈ 100 Hz, EMG ≈ 73–81 Hz.

### 3.1 Computed values of every candidate recording

| Recording | Rows (raw) | Dur. [s] | Max ‖F‖ [N] | max\|Fx\| / \|Fy\| / \|Fz\| [N] | Max ‖v‖ [m/s] | max \|vx\| / \|vy\| / \|vz\| [m/s] | Start–end distance [m] |
|---|---|---|---|---|---|---|---|
| tes0 | 1,218 (1,857) | 17.2 | 53.80 | 25.96 / 38.11 / 38.94 | 0.69 | 0.52 / 0.34 / 0.50 | 2.48 |
| tes1 | 1,186 (1,525) | 13.9 | 59.79 | 37.14 / 44.39 / 35.89 | 16.9 ⚠ | 8.3 / 15.1 / 6.0 ⚠ | 2.58 |
| tes2 | 1,105 (1,564) | 14.3 | 37.96 | 9.08 / 15.67 / 36.73 | 0.60 | 0.49 / 0.48 / 0.31 | 2.60 |
| tes3 | 834 (1,147) | 10.2 | 40.68 | 12.57 / 10.77 / 39.54 | 17.6 ⚠ | 10.3 / 16.2 / 5.8 ⚠ | 2.42 |
| tes4 | 787 (1,207) | 10.4 | 40.65 | 22.16 / 8.87 / 37.35 | 0.91 | 0.76 / 0.55 / 0.62 | 2.43 |
| tes5 | 224 (401) | 2.7 | 96.74 | 42.58 / 41.16 / 76.50 | 0.14 | 0.12 / 0.06 / 0.06 | 0.11 |
| `filtered_data.csv` (= tes0, processed) | 1,216 | — | 53.80 | 25.96 / 38.11 / 38.94 | (cm units) | — | — |
| `sf_test_data.csv` (= tes1, processed) | 1,184 | — | 59.79 | 37.14 / 44.39 / 35.89 | (cm units) | — | — |
| `ur10…/data/data_set4_*.csv` (= tes4) | 768 / 768 / 750 | 10.2 | 40.65 | 22.16 / 8.87 / 37.35 | `speed_*` columns, unknown units | — | — |

⚠ marks values dominated by VICON dropout jumps (raw maxima ≈ 185 m/s): the tracking glitches,
not the motion.

### 3.2 Matching against the 10 demonstrations

| Source | Demo | Paper samples | Paper max F [N] | Paper max v [m/s] | Best candidate | Computed rows / ‖F‖ / v | Match? |
|---|---|---|---|---|---|---|---|
| HH | 1 | 10,967 | 81.39 | 0.134 | — | — | **not found** |
| HH | 2 | 11,707 | 70.25 | 0.126 | — | — | **not found** |
| HH | 3 | 10,894 | 72.18 | 0.139 | — | — | **not found** |
| HH | 4 | 14,604 | 76.39 | 0.06 | — | — | **not found** |
| HH | 5 | 7,494 | 74.96 | 0.066 | — | — | **not found** |
| HR | 1 | 3,770 | 211.00 | 0.060 | — | — | **not found** |
| HR | 2 | 5,640 | 275.77 | 0.061 | — | — | **not found** |
| HR | 3 | 4,596 | 235.81 | 0.061 | — | — | **not found** |
| HR | 4 | 4,272 | 294.97 | 0.061 | — | — | **not found** |
| HR | 5 | 4,780 | 273.67 | 0.061 | — | — | **not found** |

Why none of tes0–tes5 can be a paper demonstration:

- **Samples.** The recordings have 224–1,218 rows, against 3,770–14,604 in the paper. Even
  all six together (5,354 synced rows) match no single demonstration.
- **Force.** Max ‖F‖ is 38–97 N. HR demonstrations peak at 211–295 N. HH demonstrations peak at
  70–81 N, and only tes5 (96.7 N, 2.7 s long) comes near that range.
- **Speed.** Clean recordings reach 0.6–0.9 m/s, 5–15× faster than the paper's 0.06–0.14 m/s.
  There is no 0.06 m/s cap, so these are not HR recordings.
- **Motion pattern.** Each recording is one ≈2.5 m transfer that ends far from its start. The
  paper's demonstrations contain six ±x/±y/±z motions and return to the origin (§5.2).
- **Setup.** No robot topic is recorded, and EMG is present, which the paper does not use.

---

## 4. Legacy WRF weight-fitting code

**Location:** `comanipulation/Notebooks/Models_Evaluation_RF_Stochastic_weighting.ipynb`. The
kernel is Python 2.7.12, with GraphLab Create 2.1 and scikit-learn 0.18.x (the
`sklearn.cross_validation` deprecation warning dates it to 0.18). A licence banner in cell 1
expires Sep 2017, and data paths contain `31_10_16`, so this is **2016–2017 work**. File mtime is
2020-02-26.

**What it does:**

- It trains an sklearn RF (10 trees) on F/T → `Rx` (an orientation angle, from a ball-balancing
  HRC task; the plots are labelled "Angle deg").
- It builds the tree-prediction matrix `H` with a leading column of ones (the bias `C0`).
- It fits `[C0, w_1..w_T]` by mini-batch SGD on squared error, on a **separate** split
  (`test_data1`).
- It then compares against GraphLab linear regression (a Newton solver) on the same `H`
  (cells 57–63). That comparison is the analogue of SPEC's `lstsq` extension.

Quoted verbatim (Python 2), with the e-mail/credential cells omitted. The function name
`logistic_regression_SG` and the "log likelihood" print messages are leftovers from a
classification template. The update is the least-squares (LMS) gradient:

`…:cell 4`
```python
def predict_output(feature_matrix, coefficients):
    # Take dot product of feature_matrix and coefficients
    predictions = np.dot(feature_matrix, coefficients)

    return predictions
```

`…:cell 6`
```python
def feature_derivative(errors, feature):

    # Compute the dot product of errors and feature
    ## YOUR CODE HERE
    derivative = 2 * np.dot(errors, feature)

    return derivative
```

`…:cell 10` (the SGD solver)
```python
def logistic_regression_SG(feature_matrix, sentiment, initial_coefficients, step_size, batch_size, max_iter):
    # make sure it's a numpy array
    coefficients = np.array(initial_coefficients)
    # set seed=1 to produce consistent results
    np.random.seed(seed=1)
    # Shuffle the data before starting
    permutation = np.random.permutation(len(feature_matrix))
    feature_matrix = feature_matrix[permutation,:]
    sentiment = sentiment[permutation]

    i = 0 # index of current batch
    # Do a linear scan over data
    for itr in xrange(max_iter):
        predictions = predict_output(feature_matrix[i:i+batch_size,:],coefficients)

        gradient_sum_squares=0
        errors = sentiment[i:i+batch_size] - predictions
        for j in xrange(len(coefficients)): # loop over each coefficient

            derivative =feature_derivative(errors,feature_matrix[i:i+batch_size,j])
            gradient_sum_squares+=derivative**2
            # compute the product of the step size, the derivative, and the **normalization constant** (1./batch_size)
            ### YOUR CODE HERE
            coefficients[j] += (1./batch_size)*step_size*derivative

        # Checking whether log likelihood is increasing

        gradient_magnitude=(gradient_sum_squares)**0.5

        if itr <= 15 or (itr <= 1000 and itr % 100 == 0) or (itr <= 10000 and itr % 1000 == 0) \
         or itr % 10000 == 0 or itr == max_iter-1:
            data_size = len(feature_matrix)
            print 'Iteration %*d: Average log likelihood (of data points in batch [%0*d:%0*d]) = %.8f' % \
                (int(np.ceil(np.log10(max_iter))), itr, \
                 int(np.ceil(np.log10(data_size))), i, \
                 int(np.ceil(np.log10(data_size))), i+batch_size, gradient_magnitude)

        # if we made a complete pass over data, shuffle and restart
        i += batch_size
        if i+batch_size > len(feature_matrix):
            permutation = np.random.permutation(len(feature_matrix))
            feature_matrix = feature_matrix[permutation,:]
            sentiment = sentiment[permutation]
            i = 0

    # We return the list of log likelihoods for plotting purposes.
    return coefficients
```

`…:cell 29` (tree-prediction matrix H, with the bias column)
```python
def get_trees_prediction(RFmodel, test_data):
    num_est = RFmodel.n_estimators
    prediction = np.zeros([len(test_data), num_est + 1])

    for i in range(num_est + 1):
        if i == 0:
            prediction[:, 0] = np.ones(len(test_data))
        else:
            estimator = RFmodel.estimators_[i - 1]
            prediction[:, i] = estimator.predict(test_data)

    return prediction
```

`…:cell 33` and `…:cell 34` (train and test wrappers)
```python
def train_SW_RF(RF_model, traindata, target, step_size, batch_size, num_passes):
    trees_prediction = get_trees_prediction(RF_model, traindata)
    num_iterations = num_passes * int(len(trees_prediction) / batch_size)
    coefficients_sgd = logistic_regression_SG(
        trees_prediction,
        target,
        initial_coefficients=np.zeros(11),
        step_size=step_size,
        batch_size=batch_size,
        max_iter=num_iterations,
    )
    err = predict_output(trees_prediction, coefficients_sgd) - target
    training_error = (err.sum()) ** 2
    return RF_model, coefficients_sgd, training_err
```
```python
def test_SW_RF(SG_coef,RF_model,test_data,target,verbose=False):
    trees_predictions=get_trees_prediction(RF_model,test_data)
    overallprediction=predict_output(trees_predictions,SG_coef)

    err=overallprediction-target
    testing_error=(err.sum())**2
    [... plotting lines omitted ...]
    return testing_error
```

`…:cells 35, 38, 39` (the run: three-way split, forest, SGD settings)
```python
data1, data2 = data.random_split(0.5, seed=10)
train_data1 = data1
test_data1, test_data2 = data2.random_split(0.8, seed=10)
```
```python
rf_r = RandomForestRegressor(
    n_estimators=10, min_samples_leaf=2, max_features=4, oob_score=True, random_state=1
)
rf_r.fit(train_data_np, Rx_train)
```
```python
step_size = 1e-6
batch_size = 20
num_passes = 2000
_, coefficients_sgd, error = train_SW_RF(
    rf_r, test_data_np1, Rx_test1, step_size, batch_size, num_passes
)
```

### 4.1 How the prototype differs from the paper and SPEC

| Aspect | Legacy prototype | Paper / SPEC | Note for Phase 2 |
|---|---|---|---|
| Update rule | `c_j += (α/B)·2·Σ e·h_j` (mini-batch, factor 2 from cell 6) | `w += α e h`, per sample | With B = 1 the rule is the paper's LMS with effective step 2α |
| Bias C0 | column of ones, fitted with the same step | `C0 += α e` | Equivalent |
| Initialisation | `np.zeros(T+1)` (w = 0, C0 = 0) | not stated; SPEC recommends w = 1/T | Owner decision (Q4) |
| Stopping | fixed `num_passes × ⌊N/B⌋` iterations; gradient norm only printed | `k ≤ K_max` and `J > C_th` | No legacy value for C_th |
| Shuffling | permutation at start and after each full pass; `np.random.seed(1)` | shuffled | Matches SPEC `shuffle=True` |
| Data for the weights | separate split (`test_data1`) | separate demonstration (D3) | Legacy used **random-row** splits; SPEC requires splits by demonstration |
| Error reported | `(Σ err)²`, the square of the summed residual, not MSE | NRMSE (Eq. 9–10) | Do not port |
| Bug | `train_SW_RF` returns the global `training_err` (MSE from cell 25, printed 32.555) instead of the local `training_error` | — | Do not port |

---

## 5. Parameters recovered

Only the first block relates to the WRF method. Nothing in `old_files` gives the paper's actual
hyperparameters for Figs. 12–14.

| Name | Value | Source | Applies to |
|---|---|---|---|
| Weight solver | mini-batch SGD on squared error over `[1, h_1..h_T]` | `comanipulation/Notebooks/Models_Evaluation_RF_Stochastic_weighting.ipynb:cell 10` | 2017 prototype |
| Weight init | zeros (w and C0) | same notebook `:cell 33` (`initial_coefficients=np.zeros(11)`), `:cell 32` | 2017 prototype |
| Step size α | `1e-6` (B = 20, 2000 passes); earlier trial `1e-5` (B = 1, 2 passes) | `:cell 39`; `:cell 32` | 2017 prototype |
| Batch size | 20 (also 1) | `:cell 39`; `:cell 32` | 2017 prototype |
| Epochs (K_max analogue) | 2000 passes (also 2) | `:cell 39`; `:cell 32` | 2017 prototype |
| Tolerance C_th | **none** (gradient norm printed only) | `:cell 10` | 2017 prototype |
| Shuffle seed | `np.random.seed(1)`, reshuffle each pass | `:cell 10` | 2017 prototype |
| Forest for weighting | `n_estimators=10, min_samples_leaf=2, max_features=4, oob_score=True, random_state=1` | `:cell 28`, `:cell 38` | 2017 prototype |
| Split | 50 % trees / 40 % weights / 10 % test, random rows, `seed=10` | `:cell 35` | 2017 prototype |
| Earlier pre-trained RF | `n_estimators=900, max_features=2, min_samples_leaf=10` (pkl absent) | `:cell 24` (printed repr) | 2017 prototype |
| Environment | Python 2.7.12, GraphLab Create 2.1, sklearn 0.18.x | `:cell 1` output | 2017 prototype |
| RF CV grid | `max_features` 2–20; `n_estimators` 100–1900 step 200; `min_samples_leaf` 2–42 step 10; 3-fold `KFold` | `comanipulation/Notebooks/Data_analysis-15-03-17_Nope_comp.ipynb:cell 3` (same helper in all `Data_analysis*`) | 2017 helper; no evidence it produced paper models |
| F/T sample rate | ≈101 Hz (NetFT), VICON ≈100 Hz | computed from header stamps, `comanipulation/data/tes*/…csv` | **3 Mar 2020 recordings only**, not the paper demos |
| Position units in 2020 notebooks | VICON m × 100 → cm | `comanipulation/Notebooks/Data_analysis_comanpuation_19_05_2020-RF.ipynb:cell 21` | 2020 EMG study |
| 2020 filtering | moving mean window 65 + step filter threshold 4 | same notebook `:cell 31` | 2020 EMG study |
| UR10 PID | Kp = 5, Ki = 0.01, Kd = 0.7 per axis | `ur10_comanipulation(2)/scripts/test.py:54-56`; `…/test_copy.py:42-44` | **UR10 sim, out of scope; do not use** |
| UR10 RF models | `n_estimators=150`, `n_features_=11`, `min_samples_leaf=1`, `max_features=None`, `max_depth=None`, sklearn 0.20.4 | byte scan of `ur10_comanipulation(2)/models/RF_r3_x_model.joblib` (same for all 4 RF files) | **out of scope** |

**Not found anywhere**, so the values come from the owner or are marked "chosen for this repo":

- the paper's α, K_max and C_th;
- the paper's forest hyperparameters;
- the demonstration sample rate;
- the control-loop rate;
- the Table 1 PI gains (41.0/0.5, 2.5/0.0) and the 20 mm switching threshold (searched for
  `41.0`, `2.5`, `0.06`, `20 mm`/`0.02` in all text files: no hits);
- the IFC model;
- the VICON → robot-base transform.

---

## 6. Hypotheses

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| **H1** | `comanipulation/data` holds the 10 demos (5 HH + 5 HR) and maybe validation trials | **Rejected** | §3: six short F/T + VICON + EMG recordings from one session on 3 Mar 2020. None matches on samples, force, speed, motion pattern or setup, and there are no robot topics, so they cannot be HR. No validation trials. |
| **H2** | `comanipulation/Notebooks` holds the training/evaluation behind Figs. 12–14 | **Rejected** | No notebook computes NRMSE, uses HH/HR data, or applies a D1–D5 split. The 2020 notebooks are an EMG + F/T → displacement study (GraphLab RF, boosted trees, linear, RNN) on tes0–tes5. The 2017 notebooks are calibration and ball-balance work whose data folders are absent. The only WRF-related code is the 2017 prototype (§4): it is the method's origin, not the paper's results. |
| **H3** | `ur10_comanipulation(2)` is a separate, later effort | **Confirmed** | `package.xml` names `ur10_comanipulation`. Files date from Dec 2020 to Jan 2021. Scripts use `moveit_commander`, UR DH parameters (`forward_kinematics.py:16,24`) and `ur_gazebo`/`ur5_moveit_config` (`launch/test_all.launch`). `test.py` replays offline predictions (`dx_rnn`) from `data_set4_validationset.csv`. The sibling `coman_moveit_config/` (SRDF robot `ur10_comanipulation`) belongs to the same effort. |
| **H4** | `ur10…/models` (20 files) are pickled models, trained on Motoman or UR10 data? | **Confirmed as pickles; trained on neither** | 12 sklearn 0.20.4 `LinearRegression`, 4 sklearn 0.20.4 `RandomForestRegressor`, 4 Keras RNN pickles. The 11 input features are `Fx_n…Tz_n, emg_RAsgl_n, emg_RFsgl_n, disp_{x,y,z}_p1` (`scripts/test.py`), i.e. the 2020 F/T + EMG recordings. `data/data_set4_*.csv` is tes4: identical timestamps and forces (§3.1). Not paper models. Never shipped, never unpickled. |
| **H5** | Motoman deployment code (ROS-I Indigo node, PI loop, IFC) may be elsewhere or absent | **Confirmed absent** | No file mentions `SDA10D`, `motoman`, ROS-Industrial, Table 1 gains or the 20 mm switch. Rosbags record no robot topics. Recorded as **missing**; no UR10 code is substituted. |

---

## 7. Owner answers and decisions (2026-12-20)

Answers were given by the owner in conversation. Where the owner pointed to the paper, the paper
was checked: `paper/HR_comanipulation_alyacoub.pdf`, extracted with `pdftotext`. See §9.

| # | Question | Owner's answer | Decision for this repo |
|---|---|---|---|
| Q1 | Hard-coded SMTP password in 17 notebooks | "No need for this at all now" | Closed. The notebooks are never copied whole (CLAUDE.md rule 4), and the e-mail helpers are never ported. |
| Q2 | Where are the 10 HH/HR demos and validation trials? | "Not sure, should be in data folders" | **Not found.** All 221 files in `old_files` were checked (§3), and none matches. A name-only search of `~` (no files opened) found no other candidate. The only other rosbags are `~/Downloads/emg_incremantal_learning/data/participant_*.bag`, which look like a separate EMG study. They are outside `$WRF_LEGACY_DIR` and were not inspected. Notebooks 01 and 02 stay **blocked on data**, and Phases 1–2 plus notebook 00 (synthetic) do not need it. |
| Q3 | Later WRF code, or thesis as a source for α, K_max, C_th, forest settings? | "I assume so" | Neither the later code nor the thesis is available here, and the paper states none of these values (§9). Until a source file is supplied, every such default is labelled **"chosen for this repo, not from the paper"** (rule 6). The 2017 prototype values (§5) are cited as legacy context only. |
| Q4 | Initialise weights at 0 (legacy) or 1/T (SPEC)? | Defer to the paper | The paper is **silent**: Algorithm 4.1 has no initialisation step. Keep SPEC's default w = 1/T, C0 = 0, so that WRF starts exactly at RF. Document it as chosen for this repo, and note that the 2017 prototype used zeros. No new API parameter is added (that would deviate from SPEC §2). |
| Q5 | Ignore tes0–tes5? | Defer to the paper | The paper uses only F/T (Schunk FTD-Delta SI-660-60) and VICON; **no EMG**. tes0–tes5, `filtered_data.csv`, `sf_*_data.csv` and the 2020 notebooks are **ignored**, and they are never used as a stand-in. |
| Q6 | 2017 data folders (Fig. 7 calibration) | "Ignore this now" | Ignored. The Fig. 7 transform is described in docs from the paper only. |
| Q7 | Is `coman_moveit_config/` part of the UR10 work? | Doesn't remember | Classified **out of scope** on the evidence: its SRDF robot is `ur10_comanipulation`, it dates from Dec 2020 like the UR10 package, and it has no Motoman reference. Action: ignore. |
| Q8 | Demonstration sample rate and control rate? | No | Unknown: the paper states no rates (the string "Hz" does not occur). The closed-loop notebook uses 100 Hz, **chosen for this repo** (SPEC §6). The demonstration rate is recorded as unknown. |

---

## 8. Per-file table (all 221 files)

Generated by `tools/triage/file_table.py`; descriptions follow the evidence above.
"Duplicate of" points to the first path with the same SHA-256 in sorted order. Sizes are KiB;
mtimes are local.

| # | Path (relative to `$WRF_LEGACY_DIR`) | Type | Size | Modified | SHA-256 (12) | What it is | Evidence | Paper section/figure | Action |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `coman_moveit_config/.setup_assistant` | ROS config (MoveIt) | 312 B | 2020-12-25 | `3249f7da2852` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 2 | `coman_moveit_config/CMakeLists.txt` | ROS config (MoveIt) | 308 B | 2020-12-25 | `978d8d1760ce` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 3 | `coman_moveit_config/config/chomp_planning.yaml` | ROS config (MoveIt) | 486 B | 2020-12-25 | `e9640b7c87ff` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 4 | `coman_moveit_config/config/fake_controllers.yaml` | ROS config (MoveIt) | 321 B | 2020-12-25 | `b2041514c241` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 5 | `coman_moveit_config/config/joint_limits.yaml` | ROS config (MoveIt) | 1 KiB | 2020-12-25 | `523fa556ba76` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 6 | `coman_moveit_config/config/kinematics.yaml` | ROS config (MoveIt) | 147 B | 2020-12-25 | `367229570d71` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 7 | `coman_moveit_config/config/ompl_planning.yaml` | ROS config (MoveIt) | 9 KiB | 2020-12-25 | `42c8d1d82b18` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 8 | `coman_moveit_config/config/ros_controllers.yaml` | ROS config (MoveIt) | 712 B | 2020-12-25 | `2286f2816bdc` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 9 | `coman_moveit_config/config/sensors_3d.yaml` | ROS config (MoveIt) | 385 B | 2020-12-25 | `bcd2ffeaeb28` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 10 | `coman_moveit_config/config/ur10_comanipulation.srdf` | ROS config (MoveIt) | 4 KiB | 2020-12-25 | `6c6c1025f28f` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 11 | `coman_moveit_config/launch/chomp_planning_pipeline.launch.xml` | ROS config (MoveIt) | 1003 B | 2020-12-25 | `9b31780f01af` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 12 | `coman_moveit_config/launch/default_warehouse_db.launch` | ROS config (MoveIt) | 711 B | 2020-12-25 | `67490200422e` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 13 | `coman_moveit_config/launch/demo.launch` | ROS config (MoveIt) | 3 KiB | 2020-12-25 | `583941516a3b` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 14 | `coman_moveit_config/launch/demo_gazebo.launch` | ROS config (MoveIt) | 3 KiB | 2020-12-25 | `90248d2f52dd` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 15 | `coman_moveit_config/launch/fake_moveit_controller_manager.launch.xml` | ROS config (MoveIt) | 368 B | 2020-12-25 | `1d8b80578828` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 16 | `coman_moveit_config/launch/gazebo.launch` | ROS config (MoveIt) | 984 B | 2020-12-25 | `d108f509083b` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 17 | `coman_moveit_config/launch/joystick_control.launch` | ROS config (MoveIt) | 621 B | 2020-12-25 | `933827068fde` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 18 | `coman_moveit_config/launch/move_group.launch` | ROS config (MoveIt) | 4 KiB | 2020-12-25 | `97e597ec5027` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 19 | `coman_moveit_config/launch/moveit.rviz` | ROS config (MoveIt) | 19 KiB | 2020-12-25 | `a40f143bfaa1` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 20 | `coman_moveit_config/launch/moveit_rviz.launch` | ROS config (MoveIt) | 569 B | 2020-12-25 | `e2627e8e04fb` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 21 | `coman_moveit_config/launch/ompl_planning_pipeline.launch.xml` | ROS config (MoveIt) | 963 B | 2020-12-25 | `f1ebec217e93` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 22 | `coman_moveit_config/launch/planning_context.launch` | ROS config (MoveIt) | 1 KiB | 2020-12-23 | `09d48b20eb5e` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 23 | `coman_moveit_config/launch/planning_pipeline.launch.xml` | ROS config (MoveIt) | 330 B | 2020-12-25 | `6275004e9c4a` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 24 | `coman_moveit_config/launch/ros_controllers.launch` | ROS config (MoveIt) | 371 B | 2020-12-25 | `d98df7842dfb` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 25 | `coman_moveit_config/launch/run_benchmark_ompl.launch` | ROS config (MoveIt) | 811 B | 2020-12-25 | `e019b9942569` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 26 | `coman_moveit_config/launch/sensor_manager.launch.xml` | ROS config (MoveIt) | 783 B | 2020-12-25 | `557f22395ffb` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 27 | `coman_moveit_config/launch/setup_assistant.launch` | ROS config (MoveIt) | 538 B | 2020-12-25 | `abd67938c12c` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 28 | `coman_moveit_config/launch/trajectory_execution.launch.xml` | ROS config (MoveIt) | 1 KiB | 2020-12-25 | `7625af490d22` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 29 | `coman_moveit_config/launch/ur10_comanipulation_moveit_controller_manager.launch.xml` | ROS config (MoveIt) | 522 B | 2020-12-25 | `3c670bb7fc6e` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 30 | `coman_moveit_config/launch/ur10_comanipulation_moveit_sensor_manager.launch.xml` | ROS config (MoveIt) | 20 B | 2020-12-25 | `5559e003df14` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 31 | `coman_moveit_config/launch/warehouse.launch` | ROS config (MoveIt) | 523 B | 2020-12-25 | `140fe17e52d8` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 32 | `coman_moveit_config/launch/warehouse_settings.launch.xml` | ROS config (MoveIt) | 675 B | 2020-12-25 | `8fba5e61ea2d` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 33 | `coman_moveit_config/package.xml` | ROS config (MoveIt) | 1 KiB | 2020-12-25 | `dafc0890c137` | MoveIt Setup Assistant package for robot `ur10_comanipulation` (Dec 2020) | SRDF `<robot name="ur10_comanipulation">` | none | ignore (out of scope) |
| 34 | `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis-13-03-17_Nope_comp-2-checkpoint.ipynb` | notebook (Jupyter autosave) | 506 KiB | 2023-04-11 | `db354632e6ff` | Mar 2017 'moving object with robot' analysis: linear GD VICON pose <-> F/T, RF CV grid helper; contains hard-coded SMTP password (cells 4-5) | reads `../data/trail5\|6\|7_15_3_17\|9_15_3_17\|1_17_3_17_small` (absent) | possibly pre-study for §5 (unconfirmed) | ignore; do not publish (credential) |
| 35 | `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis-15-03-17_Nope_comp-checkpoint.ipynb` | notebook (Jupyter autosave) | 472 KiB | 2020-05-18 | `75f26276cf7a` | Mar 2017 'moving object with robot' analysis: linear GD VICON pose <-> F/T, RF CV grid helper; contains hard-coded SMTP password (cells 4-5) | reads `../data/trail5\|6\|7_15_3_17\|9_15_3_17\|1_17_3_17_small` (absent) | possibly pre-study for §5 (unconfirmed) | ignore; do not publish (credential) |
| 36 | `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis-checkpoint.ipynb` | notebook (autosave) | 1278 KiB | 2020-05-18 | `399169d92c5c` | Jupyter autosave of Data_analysis.ipynb (same code) | code diff empty | see twin | ignore; do not publish (credential) |
| 37 | `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis_comanpuation_19_05_2020-LR-checkpoint.ipynb` | notebook (Jupyter autosave) | 93 KiB | 2020-05-18 | `868d65071450` | EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / linear / RNN); no tree weighting; hard-coded SMTP password in helper cells | cells 15-53 read `../data/tes*`; targets `disp_x/y/z` | none (not WRF, not Tables 2-3 data) | ignore; do not publish (credential) |
| 38 | `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis_comanpuation_19_05_2020-RF-checkpoint.ipynb` | notebook (Jupyter autosave) | 1131 KiB | 2020-05-18 | `34c5d908c2e3` | EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / linear / RNN); no tree weighting; hard-coded SMTP password in helper cells | cells 15-53 read `../data/tes*`; targets `disp_x/y/z` | none (not WRF, not Tables 2-3 data) | ignore; do not publish (credential) |
| 39 | `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis_comanpuation_19_05_2020-RNN-checkpoint.ipynb` | notebook (Jupyter autosave) | 830 KiB | 2020-05-18 | `d9ed44bfb11d` | EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / linear / RNN); no tree weighting; hard-coded SMTP password in helper cells | cells 15-53 read `../data/tes*`; targets `disp_x/y/z` | none (not WRF, not Tables 2-3 data) | ignore; do not publish (credential) |
| 40 | `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis_comanpuation_19_05_2020-checkpoint.ipynb` | notebook (Jupyter autosave) | 1081 KiB | 2020-05-18 | `2a84dc8c0247` | EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / linear / RNN); no tree weighting; hard-coded SMTP password in helper cells | cells 15-53 read `../data/tes*`; targets `disp_x/y/z` | none (not WRF, not Tables 2-3 data) | ignore; do not publish (credential) |
| 41 | `comanipulation/Notebooks/Data_analysis-13-03-17_Nope_comp-2.ipynb` | notebook | 506 KiB | 2023-04-11 | `db354632e6ff` | Duplicate of `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis-13-03-17_Nope_comp-2-checkpoint.ipynb` | reads `../data/trail5\|6\|7_15_3_17\|9_15_3_17\|1_17_3_17_small` (absent) | possibly pre-study for §5 (unconfirmed) | ignore (duplicate); credential |
| 42 | `comanipulation/Notebooks/Data_analysis-13-03-17_Nope_comp.ipynb` | notebook | 616 KiB | 2020-02-26 | `dfe20462c584` | Mar 2017 'moving object with robot' analysis: linear GD VICON pose <-> F/T, RF CV grid helper; contains hard-coded SMTP password (cells 4-5) | reads `../data/trail5\|6\|7_15_3_17\|9_15_3_17\|1_17_3_17_small` (absent) | possibly pre-study for §5 (unconfirmed) | ignore; do not publish (credential) |
| 43 | `comanipulation/Notebooks/Data_analysis-15-03-17_Nope_comp-Copy2.ipynb` | notebook | 1423 KiB | 2020-02-26 | `2f884445e852` | Mar 2017 'moving object with robot' analysis: linear GD VICON pose <-> F/T, RF CV grid helper; contains hard-coded SMTP password (cells 4-5) | reads `../data/trail5\|6\|7_15_3_17\|9_15_3_17\|1_17_3_17_small` (absent) | possibly pre-study for §5 (unconfirmed) | ignore; do not publish (credential) |
| 44 | `comanipulation/Notebooks/Data_analysis-15-03-17_Nope_comp.ipynb` | notebook | 472 KiB | 2020-05-18 | `75f26276cf7a` | Duplicate of `comanipulation/Notebooks/.ipynb_checkpoints/Data_analysis-15-03-17_Nope_comp-checkpoint.ipynb` | reads `../data/trail5\|6\|7_15_3_17\|9_15_3_17\|1_17_3_17_small` (absent) | possibly pre-study for §5 (unconfirmed) | ignore (duplicate); credential |
| 45 | `comanipulation/Notebooks/Data_analysis-15-03-18_Nope.ipynb` | notebook | 825 KiB | 2020-02-26 | `3577086395a8` | Mar 2017 'moving object with robot' analysis: linear GD VICON pose <-> F/T, RF CV grid helper; contains hard-coded SMTP password (cells 4-5) | reads `../data/trail5\|6\|7_15_3_17\|9_15_3_17\|1_17_3_17_small` (absent) | possibly pre-study for §5 (unconfirmed) | ignore; do not publish (credential) |
| 46 | `comanipulation/Notebooks/Data_analysis.ipynb` | notebook | 1277 KiB | 2023-04-11 | `aa82e543827e` | Feb 2017 VICON-vs-robot-base frame calibration (linear GD); SMTP password in helpers | reads `../data/VICON_VS_ROBOTbase_trial0_{LW,SWS}_24_02_17` (absent) | possibly Fig. 7 frames (unconfirmed) | ignore; do not publish (credential) |
| 47 | `comanipulation/Notebooks/Data_analysis_comanpuation_19_05_2020-LR.ipynb` | notebook | 834 KiB | 2020-06-02 | `2569e01e9175` | EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / linear / RNN); no tree weighting; hard-coded SMTP password in helper cells | cells 15-53 read `../data/tes*`; targets `disp_x/y/z` | none (not WRF, not Tables 2-3 data) | ignore; do not publish (credential) |
| 48 | `comanipulation/Notebooks/Data_analysis_comanpuation_19_05_2020-RF.ipynb` | notebook | 825 KiB | 2020-06-02 | `0fe3a3baa7bb` | EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / linear / RNN); no tree weighting; hard-coded SMTP password in helper cells | cells 15-53 read `../data/tes*`; targets `disp_x/y/z` | none (not WRF, not Tables 2-3 data) | ignore; do not publish (credential) |
| 49 | `comanipulation/Notebooks/Data_analysis_comanpuation_19_05_2020-RNN.ipynb` | notebook | 831 KiB | 2020-05-18 | `ebecb87eb7fe` | EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / linear / RNN); no tree weighting; hard-coded SMTP password in helper cells | cells 15-53 read `../data/tes*`; targets `disp_x/y/z` | none (not WRF, not Tables 2-3 data) | ignore; do not publish (credential) |
| 50 | `comanipulation/Notebooks/Data_analysis_comanpuation_19_05_2020.ipynb` | notebook | 1132 KiB | 2020-06-02 | `9f67f8d27af9` | EMG + F/T -> per-step displacement study on tes0-tes5 (GraphLab RF / boosted trees / linear / RNN); no tree weighting; hard-coded SMTP password in helper cells | cells 15-53 read `../data/tes*`; targets `disp_x/y/z` | none (not WRF, not Tables 2-3 data) | ignore; do not publish (credential) |
| 51 | `comanipulation/Notebooks/LR_RMSE_vs_features` | figure (SVG, no ext.) | 42 KiB | 2020-05-18 | `11d8a191632e` | RMSE-vs-feature-set plot (RF / LR / boosted tree) from 2020 EMG study | `file` = SVG | none | ignore |
| 52 | `comanipulation/Notebooks/Models_Evaluation_RF_Stochastic_weighting.ipynb` | notebook | 531 KiB | 2020-02-26 | `8b2d2d75143c` | Prototype of stochastic tree weighting (SGD on tree-prediction matrix + bias column). 2017, Py2.7/GraphLab, ball-balance data (Rx/Ry/Rz targets) | cells 4,10,29,33,34,39; data paths `trial_ali*_hc_31_10_16` (absent) | §4.2 Eq. 7-8, Alg. 4.1 (method origin only) | reference (method) |
| 53 | `comanipulation/Notebooks/RF_RMSE_vs_features` | figure (SVG, no ext.) | 38 KiB | 2020-05-18 | `0d764b1988e0` | RMSE-vs-feature-set plot (RF / LR / boosted tree) from 2020 EMG study | `file` = SVG | none | ignore |
| 54 | `comanipulation/Notebooks/X axis model f4.png` | figure | 24 KiB | 2020-05-18 | `ba6d2018cb0a` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 55 | `comanipulation/Notebooks/X axis model f4.svg` | figure | 37 KiB | 2020-05-18 | `0b98f4fcf230` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 56 | `comanipulation/Notebooks/Y axis model f3.png` | figure | 26 KiB | 2020-05-18 | `abd1ab87652b` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 57 | `comanipulation/Notebooks/Y axis model f3.svg` | figure | 39 KiB | 2020-05-18 | `b31189d587e4` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 58 | `comanipulation/Notebooks/Z axis model f3.png` | figure | 24 KiB | 2020-05-18 | `3381196c2332` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 59 | `comanipulation/Notebooks/Z axis model f3.svg` | figure | 40 KiB | 2020-05-18 | `461725f57afc` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 60 | `comanipulation/Notebooks/boostedTree_RMSE_vs_features` | figure (SVG, no ext.) | 39 KiB | 2020-05-18 | `3f0965b3a6b1` | RMSE-vs-feature-set plot (RF / LR / boosted tree) from 2020 EMG study | `file` = SVG | none | ignore |
| 61 | `comanipulation/Notebooks/fig_X_lr_test.tif` | figure | 486 KiB | 2020-03-04 | `9f19f6332cf1` | Linear-model test plots from 2017 notebooks | savefig in Data_analysis* cells 35-38 | none | ignore |
| 62 | `comanipulation/Notebooks/fig_y_lr_test.tif` | figure | 938 KiB | 2020-02-26 | `f151e31c29b3` | Linear-model test plots from 2017 notebooks | savefig in Data_analysis* cells 35-38 | none | ignore |
| 63 | `comanipulation/Notebooks/fig_z_lr_test.tif` | figure | 938 KiB | 2020-02-26 | `8d22f1b73ada` | Linear-model test plots from 2017 notebooks | savefig in Data_analysis* cells 35-38 | none | ignore |
| 64 | `comanipulation/Notebooks/filtered_data.csv` | data (derived) | 337 KiB | 2020-05-18 | `38c998200e53` | tes0 after notebook filtering/normalisation (cm units, EMG z-scored) | first-row Fx matches tes0; written by *-LR.ipynb | none | ignore |
| 65 | `comanipulation/Notebooks/numpy-rnn-master/.ipynb_checkpoints/Building_a_Recurrent_Neural_Network_Step_by_Step_v3a-checkpoint.ipynb` | notebook/other (Jupyter autosave) | 111 KiB | 2020-06-02 | `fc3711bc5dd3` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 66 | `comanipulation/Notebooks/numpy-rnn-master/.ipynb_checkpoints/LSTM_numpy-checkpoint.ipynb` | notebook/other (Jupyter autosave) | 43 KiB | 2020-06-02 | `0b13ed31faa0` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 67 | `comanipulation/Notebooks/numpy-rnn-master/.ipynb_checkpoints/RNN_numpy-checkpoint.ipynb` | notebook/other (Jupyter autosave) | 33 KiB | 2020-05-18 | `af89d535318c` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 68 | `comanipulation/Notebooks/numpy-rnn-master/Building_a_Recurrent_Neural_Network_Step_by_Step_v3a.ipynb` | notebook/other | 142 KiB | 2020-06-02 | `d4f811f1f027` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 69 | `comanipulation/Notebooks/numpy-rnn-master/LICENSE` | notebook/other | 1 KiB | 2019-06-02 | `ea26d745f57b` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 70 | `comanipulation/Notebooks/numpy-rnn-master/LSTM_numpy.ipynb` | notebook/other | 43 KiB | 2020-06-02 | `0aec1ec6402c` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 71 | `comanipulation/Notebooks/numpy-rnn-master/README.md` | notebook/other | 1 KiB | 2019-06-02 | `1cb6edfff2dd` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 72 | `comanipulation/Notebooks/numpy-rnn-master/RNN_numpy.ipynb` | notebook/other | 35 KiB | 2020-05-18 | `654e2dce91d8` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 73 | `comanipulation/Notebooks/numpy-rnn-master/mnist_lstm.png` | notebook/other | 14 KiB | 2019-06-02 | `50eac6d59bcf` | Third-party numpy RNN/LSTM tutorial (MIT, (c) 2017 YoungJoong Kim) | README.md, LICENSE | none | ignore |
| 74 | `comanipulation/Notebooks/sf_test_data.csv` | data (derived) | 306 KiB | 2020-06-02 | `736727e3e6cc` | tes1 after the same filtering | first-row Fx matches tes1; written by *-RF.ipynb | none | ignore |
| 75 | `comanipulation/Notebooks/sf_train_data.csv` | data (derived) | 337 KiB | 2020-06-02 | `38c998200e53` | Duplicate of `comanipulation/Notebooks/filtered_data.csv` | same SHA-256 | none | ignore (duplicate) |
| 76 | `comanipulation/Notebooks/x axis model f1.png` | figure | 23 KiB | 2020-05-18 | `c75b4cf97cd2` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 77 | `comanipulation/Notebooks/x axis model f1.svg` | figure | 37 KiB | 2020-05-18 | `8da200aebc17` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 78 | `comanipulation/Notebooks/x axis model f2.png` | figure | 22 KiB | 2020-05-18 | `c544920a2702` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 79 | `comanipulation/Notebooks/x axis model f2.svg` | figure | 35 KiB | 2020-05-18 | `94752327db61` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 80 | `comanipulation/Notebooks/x axis model f3.png` | figure | 24 KiB | 2020-05-18 | `7ea4b8898777` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 81 | `comanipulation/Notebooks/x axis model f3.svg` | figure | 38 KiB | 2020-05-18 | `65834376d376` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 82 | `comanipulation/Notebooks/y axis model f1.png` | figure | 26 KiB | 2020-05-18 | `36f8a6832a3e` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 83 | `comanipulation/Notebooks/y axis model f1.svg` | figure | 39 KiB | 2020-05-18 | `f8e94d7e6182` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 84 | `comanipulation/Notebooks/y axis model f2.png` | figure | 24 KiB | 2020-05-18 | `4b5479e77070` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 85 | `comanipulation/Notebooks/y axis model f2.svg` | figure | 38 KiB | 2020-05-18 | `89f006f88a58` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 86 | `comanipulation/Notebooks/z axis model f1.png` | figure | 22 KiB | 2020-05-18 | `1e89ba3df14c` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 87 | `comanipulation/Notebooks/z axis model f1.svg` | figure | 39 KiB | 2020-05-18 | `32cb484629e0` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 88 | `comanipulation/Notebooks/z axis model f2.png` | figure | 27 KiB | 2020-05-18 | `87a9e01cc415` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 89 | `comanipulation/Notebooks/z axis model f2.svg` | figure | 39 KiB | 2020-05-18 | `22e5ac849841` | Trajectory plots `plot_traj(...)` from 2020 EMG study, feature sets f1-f4 | saved by *_19_05_2020-RF.ipynb cells 60+ | none | ignore |
| 90 | `comanipulation/data/bag2csv.py` | script (third-party) | 3 KiB | 2020-03-04 | `4b0ea4ed29b1` | rosbag -> CSV per topic; Nick Speal, McGill 2013; Python 2 | header docstring | none | reference (conversion provenance) |
| 91 | `comanipulation/data/filtered_data.csv` | data (derived) | 337 KiB | 2020-05-18 | `38c998200e53` | Duplicate of `comanipulation/Notebooks/filtered_data.csv` | first-row Fx matches tes0; written by *-LR.ipynb | none | ignore (duplicate) |
| 92 | `comanipulation/data/tes0/_slash_Vicon_pose_sync.csv` | data | 242 KiB | 2020-03-04 | `4a4985e66a09` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 93 | `comanipulation/data/tes0/_slash_diagnostics.csv` | data | 11 KiB | 2020-03-04 | `46667b6a291c` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 94 | `comanipulation/data/tes0/_slash_ft_msgs_sync.csv` | data | 148 KiB | 2020-03-04 | `3f20a147c15f` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 95 | `comanipulation/data/tes0/_slash_ft_sensor_slash_bias.csv` | data | 85 KiB | 2020-03-04 | `e4cf77a0cd11` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 96 | `comanipulation/data/tes0/_slash_ft_sensor_slash_bias_status.csv` | data | 49 KiB | 2020-03-04 | `cc247666460f` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 97 | `comanipulation/data/tes0/_slash_ft_sensor_slash_netft_data.csv` | data | 226 KiB | 2020-03-04 | `2868e30dc35a` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 98 | `comanipulation/data/tes0/_slash_muscle_eg_f.csv` | data | 173 KiB | 2020-03-04 | `8fea66ec3644` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 99 | `comanipulation/data/tes0/_slash_muscle_eg_synch.csv` | data | 163 KiB | 2020-03-04 | `fc547e4e9f78` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 100 | `comanipulation/data/tes0/_slash_muscles_activity_pub.csv` | data | 163 KiB | 2020-03-04 | `d62ee28f2b4d` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 101 | `comanipulation/data/tes0/_slash_rosout.csv` | data | 821 KiB | 2020-03-04 | `deec31cb4e98` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 102 | `comanipulation/data/tes0/_slash_rosout_agg.csv` | data | 831 KiB | 2020-03-04 | `45e1874534b7` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 103 | `comanipulation/data/tes0/_slash_vicon_slash_comm_load_slash_comm_load.csv` | data | 375 KiB | 2020-03-04 | `3ba0246fc914` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 104 | `comanipulation/data/tes0/tes0 (copy).bag` | data (rosbag) | 3572 KiB | 2020-03-04 | `8d09605d2ba3` | Raw rosbag of the recording (CSV exports alongside) | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 105 | `comanipulation/data/tes0/tes0.bag` | data (rosbag) | 3572 KiB | 2020-03-04 | `8d09605d2ba3` | Duplicate of `comanipulation/data/tes0/tes0 (copy).bag` | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore (duplicate) |
| 106 | `comanipulation/data/tes0 (copy).bag` | data (rosbag) | 3572 KiB | 2020-03-04 | `8d09605d2ba3` | Duplicate of `comanipulation/data/tes0/tes0 (copy).bag` | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore (duplicate) |
| 107 | `comanipulation/data/tes0.bag` | data (rosbag) | 3572 KiB | 2020-03-04 | `8d09605d2ba3` | Duplicate of `comanipulation/data/tes0/tes0 (copy).bag` | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore (duplicate) |
| 108 | `comanipulation/data/tes1/_slash_Vicon_pose_sync.csv` | data | 237 KiB | 2020-03-04 | `412ee471d2d4` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 109 | `comanipulation/data/tes1/_slash_diagnostics.csv` | data | 9 KiB | 2020-03-04 | `24791eebad4b` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 110 | `comanipulation/data/tes1/_slash_ft_msgs_sync.csv` | data | 145 KiB | 2020-03-04 | `e20569b9526f` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 111 | `comanipulation/data/tes1/_slash_ft_sensor_slash_bias.csv` | data | 70 KiB | 2020-03-04 | `1d27311ab559` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 112 | `comanipulation/data/tes1/_slash_ft_sensor_slash_bias_status.csv` | data | 40 KiB | 2020-03-04 | `1ded1c140494` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 113 | `comanipulation/data/tes1/_slash_ft_sensor_slash_netft_data.csv` | data | 187 KiB | 2020-03-04 | `8e4159da85ef` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 114 | `comanipulation/data/tes1/_slash_muscle_eg_f.csv` | data | 177 KiB | 2020-03-04 | `ecaadaf825ed` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 115 | `comanipulation/data/tes1/_slash_muscle_eg_synch.csv` | data | 158 KiB | 2020-03-04 | `5babfcfe1aef` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 116 | `comanipulation/data/tes1/_slash_muscles_activity_pub.csv` | data | 165 KiB | 2020-03-04 | `c73251ef1be6` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 117 | `comanipulation/data/tes1/_slash_rosout.csv` | data | 824 KiB | 2020-03-04 | `d662071d595e` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 118 | `comanipulation/data/tes1/_slash_rosout_agg.csv` | data | 835 KiB | 2020-03-04 | `fbe8fba9e435` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 119 | `comanipulation/data/tes1/_slash_vicon_slash_comm_load_slash_comm_load.csv` | data | 309 KiB | 2020-03-04 | `aa2ae58f5fb6` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 120 | `comanipulation/data/tes1/tes1.bag` | data (rosbag) | 3422 KiB | 2020-03-04 | `e8de8561780d` | Raw rosbag of the recording (CSV exports alongside) | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 121 | `comanipulation/data/tes1.bag` | data (rosbag) | 3422 KiB | 2020-03-04 | `e8de8561780d` | Duplicate of `comanipulation/data/tes1/tes1.bag` | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore (duplicate) |
| 122 | `comanipulation/data/tes2/_slash_Vicon_pose_sync.csv` | data | 220 KiB | 2020-03-04 | `e3384891e8df` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 123 | `comanipulation/data/tes2/_slash_diagnostics.csv` | data | 9 KiB | 2020-03-04 | `b9adba187ad1` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 124 | `comanipulation/data/tes2/_slash_ft_msgs_sync.csv` | data | 132 KiB | 2020-03-04 | `b88575518815` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 125 | `comanipulation/data/tes2/_slash_ft_sensor_slash_bias.csv` | data | 72 KiB | 2020-03-04 | `2b70b44c622c` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 126 | `comanipulation/data/tes2/_slash_ft_sensor_slash_bias_status.csv` | data | 41 KiB | 2020-03-04 | `1a88c24154f8` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 127 | `comanipulation/data/tes2/_slash_ft_sensor_slash_netft_data.csv` | data | 188 KiB | 2020-03-04 | `bb3368b31e60` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 128 | `comanipulation/data/tes2/_slash_muscle_eg_f.csv` | data | 152 KiB | 2020-03-04 | `ba19719e2239` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 129 | `comanipulation/data/tes2/_slash_muscle_eg_synch.csv` | data | 148 KiB | 2020-03-04 | `5d4f2e6f3fc8` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 130 | `comanipulation/data/tes2/_slash_muscles_activity_pub.csv` | data | 144 KiB | 2020-03-04 | `fcc68ad40eea` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 131 | `comanipulation/data/tes2/_slash_rosout.csv` | data | 734 KiB | 2020-03-04 | `d8cef3851683` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 132 | `comanipulation/data/tes2/_slash_rosout_agg.csv` | data | 741 KiB | 2020-03-04 | `601330efcb52` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 133 | `comanipulation/data/tes2/_slash_vicon_slash_comm_load_slash_comm_load.csv` | data | 316 KiB | 2020-03-04 | `e6d9ef0f35e8` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 134 | `comanipulation/data/tes2/tes2.bag` | data (rosbag) | 3156 KiB | 2020-03-04 | `bae4fdbaea20` | Raw rosbag of the recording (CSV exports alongside) | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 135 | `comanipulation/data/tes2.bag` | data (rosbag) | 3156 KiB | 2020-03-04 | `bae4fdbaea20` | Duplicate of `comanipulation/data/tes2/tes2.bag` | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore (duplicate) |
| 136 | `comanipulation/data/tes3/_slash_Vicon_pose_sync.csv` | data | 168 KiB | 2020-03-04 | `713a0ca7243b` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 137 | `comanipulation/data/tes3/_slash_diagnostics.csv` | data | 7 KiB | 2020-03-04 | `df615ae62680` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 138 | `comanipulation/data/tes3/_slash_ft_msgs_sync.csv` | data | 100 KiB | 2020-03-04 | `2d977ff9edce` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 139 | `comanipulation/data/tes3/_slash_ft_sensor_slash_bias.csv` | data | 53 KiB | 2020-03-04 | `32e132dd9732` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 140 | `comanipulation/data/tes3/_slash_ft_sensor_slash_bias_status.csv` | data | 30 KiB | 2020-03-04 | `722e2e6461e5` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 141 | `comanipulation/data/tes3/_slash_ft_sensor_slash_netft_data.csv` | data | 138 KiB | 2020-03-04 | `ee5f605c4b39` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 142 | `comanipulation/data/tes3/_slash_muscle_eg_f.csv` | data | 130 KiB | 2020-03-04 | `16756376aa12` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 143 | `comanipulation/data/tes3/_slash_muscle_eg_synch.csv` | data | 111 KiB | 2020-03-04 | `61f69b307b51` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 144 | `comanipulation/data/tes3/_slash_muscles_activity_pub.csv` | data | 121 KiB | 2020-03-04 | `cb68ccad31a4` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 145 | `comanipulation/data/tes3/_slash_rosout.csv` | data | 596 KiB | 2020-03-04 | `aa3f353ccc91` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 146 | `comanipulation/data/tes3/_slash_rosout_agg.csv` | data | 604 KiB | 2020-03-04 | `e85c89ee3ef6` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 147 | `comanipulation/data/tes3/_slash_vicon_slash_comm_load_slash_comm_load.csv` | data | 234 KiB | 2020-03-04 | `26aa06e4983c` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 148 | `comanipulation/data/tes3/tes3.bag` | data (rosbag) | 2503 KiB | 2020-03-04 | `836790329d0e` | Raw rosbag of the recording (CSV exports alongside) | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 149 | `comanipulation/data/tes3.bag` | data (rosbag) | 2503 KiB | 2020-03-04 | `836790329d0e` | Duplicate of `comanipulation/data/tes3/tes3.bag` | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore (duplicate) |
| 150 | `comanipulation/data/tes4/_slash_Vicon_pose_sync.csv` | data | 157 KiB | 2020-03-04 | `f399bd157252` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 151 | `comanipulation/data/tes4/_slash_diagnostics.csv` | data | 7 KiB | 2020-03-04 | `0243eb50582e` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 152 | `comanipulation/data/tes4/_slash_ft_msgs_sync.csv` | data | 94 KiB | 2020-03-04 | `cdb0eb0b6799` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 153 | `comanipulation/data/tes4/_slash_ft_sensor_slash_bias.csv` | data | 55 KiB | 2020-03-04 | `9ff1b6491967` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 154 | `comanipulation/data/tes4/_slash_ft_sensor_slash_bias_status.csv` | data | 32 KiB | 2020-03-04 | `e63bf75fd6f1` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 155 | `comanipulation/data/tes4/_slash_ft_sensor_slash_netft_data.csv` | data | 145 KiB | 2020-03-04 | `aa2b32f12b64` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 156 | `comanipulation/data/tes4/_slash_muscle_eg_f.csv` | data | 111 KiB | 2020-03-04 | `e60f3c2a6fb3` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 157 | `comanipulation/data/tes4/_slash_muscle_eg_synch.csv` | data | 105 KiB | 2020-03-04 | `cb751c02af23` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 158 | `comanipulation/data/tes4/_slash_muscles_activity_pub.csv` | data | 106 KiB | 2020-03-04 | `cde38ab37583` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 159 | `comanipulation/data/tes4/_slash_rosout.csv` | data | 529 KiB | 2020-03-04 | `f59856eba000` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 160 | `comanipulation/data/tes4/_slash_rosout_agg.csv` | data | 535 KiB | 2020-03-04 | `739065b661ed` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 161 | `comanipulation/data/tes4/_slash_vicon_slash_comm_load_slash_comm_load.csv` | data | 245 KiB | 2020-03-04 | `75ce42361e39` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 162 | `comanipulation/data/tes4/tes4.bag` | data (rosbag) | 2326 KiB | 2020-03-04 | `0ac4d4a51296` | Raw rosbag of the recording (CSV exports alongside) | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 163 | `comanipulation/data/tes4.bag` | data (rosbag) | 2326 KiB | 2020-03-04 | `0ac4d4a51296` | Duplicate of `comanipulation/data/tes4/tes4.bag` | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore (duplicate) |
| 164 | `comanipulation/data/tes5/_slash_Vicon_pose_sync.csv` | data | 45 KiB | 2020-03-04 | `268e7124e468` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 165 | `comanipulation/data/tes5/_slash_diagnostics.csv` | data | 3 KiB | 2020-03-04 | `aa9c89694b40` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 166 | `comanipulation/data/tes5/_slash_ft_msgs_sync.csv` | data | 23 KiB | 2020-03-04 | `cdaa63f9ec11` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 167 | `comanipulation/data/tes5/_slash_ft_sensor_slash_bias.csv` | data | 18 KiB | 2020-03-04 | `244d9eafed2b` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 168 | `comanipulation/data/tes5/_slash_ft_sensor_slash_bias_status.csv` | data | 11 KiB | 2020-03-04 | `105ee6fe5c00` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 169 | `comanipulation/data/tes5/_slash_ft_sensor_slash_netft_data.csv` | data | 42 KiB | 2020-03-04 | `9436c632a490` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 170 | `comanipulation/data/tes5/_slash_muscle_eg_f.csv` | data | 33 KiB | 2020-03-04 | `d40a949c81e5` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 171 | `comanipulation/data/tes5/_slash_muscle_eg_synch.csv` | data | 30 KiB | 2020-03-04 | `906cf725b841` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 172 | `comanipulation/data/tes5/_slash_muscles_activity_pub.csv` | data | 24 KiB | 2020-03-04 | `359675160d19` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 173 | `comanipulation/data/tes5/_slash_rosout.csv` | data | 154 KiB | 2020-03-04 | `982e36f8cdc1` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 174 | `comanipulation/data/tes5/_slash_rosout_agg.csv` | data | 158 KiB | 2020-03-04 | `a171e0561a2a` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 175 | `comanipulation/data/tes5/_slash_vicon_slash_comm_load_slash_comm_load.csv` | data | 82 KiB | 2020-03-04 | `2aabfdc9eb7f` | Recording 3 Mar 2020: ATI NetFT wrench, VICON pose of `comm_load`, Myo-type EMG; no robot topics | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 176 | `comanipulation/data/tes5/tes5.bag` | data (rosbag) | 727 KiB | 2020-03-04 | `4b17faa17b6c` | Raw rosbag of the recording (CSV exports alongside) | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore unless owner says otherwise |
| 177 | `comanipulation/data/tes5.bag` | data (rosbag) | 727 KiB | 2020-03-04 | `4b17faa17b6c` | Duplicate of `comanipulation/data/tes5/tes5.bag` | bag topics; ~100 Hz; 2.7-17 s each | none matched (see fingerprint table) | ignore (duplicate) |
| 178 | `ur10_comanipulation(2)/CMakeLists.txt` | ROS config / mesh / build | 7 KiB | 2020-12-22 | `7041f33e5f92` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |
| 179 | `ur10_comanipulation(2)/data/data_set4_SDdata21Aug2020.csv` | data (derived) | 277 KiB | 2020-12-24 | `4ac714dfb591` | tes4 (3 Mar 2020 recording) with derived speed/disp and model predictions | rosbag timestamps and forces identical to tes4 | none | ignore |
| 180 | `ur10_comanipulation(2)/data/data_set4_SDdata_MathModelUpdated.csv` | data (derived) | 311 KiB | 2020-12-24 | `abbd1118ae5d` | tes4 (3 Mar 2020 recording) with derived speed/disp and model predictions | rosbag timestamps and forces identical to tes4 | none | ignore |
| 181 | `ur10_comanipulation(2)/data/data_set4_validationset.csv` | data (derived) | 638 KiB | 2020-12-25 | `a43fb98ddf73` | tes4 (3 Mar 2020 recording) with derived speed/disp and model predictions | rosbag timestamps and forces identical to tes4 | none | ignore |
| 182 | `ur10_comanipulation(2)/launch/display.launch` | ROS config / mesh / build | 631 B | 2020-12-22 | `ab13a326c65c` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |
| 183 | `ur10_comanipulation(2)/launch/test_all.launch` | ROS config / mesh / build | 654 B | 2020-12-24 | `52e0789fea39` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |
| 184 | `ur10_comanipulation(2)/meshes/collision/ur10_tool.stl` | ROS config / mesh / build | 96 KiB | 2020-12-22 | `01c9961463e8` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |
| 185 | `ur10_comanipulation(2)/meshes/visual/ur10_tool.stl` | ROS config / mesh / build | 96 KiB | 2020-12-22 | `01c9961463e8` | Duplicate of `ur10_comanipulation(2)/meshes/collision/ur10_tool.stl` | package.xml `ur10_comanipulation` | none | ignore (duplicate) |
| 186 | `ur10_comanipulation(2)/models/LR_r0_x_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `aab4a6de9046` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 187 | `ur10_comanipulation(2)/models/LR_r0_y_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `046d8f76275c` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 188 | `ur10_comanipulation(2)/models/LR_r0_z_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `88a457983d3f` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 189 | `ur10_comanipulation(2)/models/LR_r1_x_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `7426a837aab2` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 190 | `ur10_comanipulation(2)/models/LR_r1_y_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `179492dcfc2c` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 191 | `ur10_comanipulation(2)/models/LR_r1_z_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `cf9f8cff4517` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 192 | `ur10_comanipulation(2)/models/LR_r2_x_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `67b5a22b2da0` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 193 | `ur10_comanipulation(2)/models/LR_r2_y_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `6cf538a4a532` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 194 | `ur10_comanipulation(2)/models/LR_r2_z_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `daf01fef5e7d` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 195 | `ur10_comanipulation(2)/models/LR_r3_x_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `d6b7137aae7d` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 196 | `ur10_comanipulation(2)/models/LR_r3_y_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `05c91589c01c` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 197 | `ur10_comanipulation(2)/models/LR_r3_z_model.joblib` | model (sklearn 0.20.4) | 734 B | 2020-12-24 | `f6001523d0f6` | LinearRegression, 4 reps x 3 axes | byte scan: class, `_sklearn_version` | none | ignore; never ship |
| 198 | `ur10_comanipulation(2)/models/RF_r2_z_model.joblib` | model (sklearn 0.20.4) | 10049 KiB | 2020-12-24 | `bb1dd7efca9b` | RandomForestRegressor, n_estimators=150, n_features_=11 (F/T+EMG+lagged disp) | byte scan of pickle fields | none | ignore; never ship |
| 199 | `ur10_comanipulation(2)/models/RF_r3_x_model.joblib` | model (sklearn 0.20.4) | 14618 KiB | 2020-12-24 | `5082c810cf49` | RandomForestRegressor, n_estimators=150, n_features_=11 (F/T+EMG+lagged disp) | byte scan of pickle fields | none | ignore; never ship |
| 200 | `ur10_comanipulation(2)/models/RF_r3_y_model.joblib` | model (sklearn 0.20.4) | 9129 KiB | 2020-12-24 | `745852150e38` | RandomForestRegressor, n_estimators=150, n_features_=11 (F/T+EMG+lagged disp) | byte scan of pickle fields | none | ignore; never ship |
| 201 | `ur10_comanipulation(2)/models/RF_r3_z_model.joblib` | model (sklearn 0.20.4) | 9862 KiB | 2020-12-24 | `f28db1521f94` | RandomForestRegressor, n_estimators=150, n_features_=11 (F/T+EMG+lagged disp) | byte scan of pickle fields | none | ignore; never ship |
| 202 | `ur10_comanipulation(2)/models/features1_RNN_r0.joblib` | model (Keras pickle) | 86 KiB | 2020-12-25 | `4093743061b6` | RNN models, features1 (F/T+EMG) | pickle header `keras.engine` | none | ignore; never ship |
| 203 | `ur10_comanipulation(2)/models/features1_RNN_r1.joblib` | model (Keras pickle) | 86 KiB | 2020-12-25 | `d0d7806104d8` | RNN models, features1 (F/T+EMG) | pickle header `keras.engine` | none | ignore; never ship |
| 204 | `ur10_comanipulation(2)/models/features1_RNN_r2.joblib` | model (Keras pickle) | 86 KiB | 2020-12-25 | `917068b1de64` | RNN models, features1 (F/T+EMG) | pickle header `keras.engine` | none | ignore; never ship |
| 205 | `ur10_comanipulation(2)/models/features1_RNN_r3.joblib` | model (Keras pickle) | 86 KiB | 2020-12-25 | `c6f946051d2c` | RNN models, features1 (F/T+EMG) | pickle header `keras.engine` | none | ignore; never ship |
| 206 | `ur10_comanipulation(2)/package.xml` | ROS config / mesh / build | 3 KiB | 2020-12-22 | `7bd005cff4b6` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |
| 207 | `ur10_comanipulation(2)/rviz/urdf.rviz` | ROS config / mesh / build | 5 KiB | 2020-12-22 | `c6299e4592dd` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |
| 208 | `ur10_comanipulation(2)/scripts/forward_kinematics.py` | script (ROS 1, rospy) | 5 KiB | 2020-12-23 | `54d44df4b0a5` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 209 | `ur10_comanipulation(2)/scripts/forward_kinematics.pyc` | script (ROS 1, rospy) | 6 KiB | 2020-12-23 | `b3b72b3a7f0f` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 210 | `ur10_comanipulation(2)/scripts/inv_kinematics.py` | script (ROS 1, rospy) | 3 KiB | 2020-12-23 | `d3942f13a820` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 211 | `ur10_comanipulation(2)/scripts/joints_velocities.py` | script (ROS 1, rospy) | 5 KiB | 2020-12-23 | `a207a33668fd` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 212 | `ur10_comanipulation(2)/scripts/robo_ctrl.py` | script (ROS 1, rospy) | 5 KiB | 2020-12-23 | `5ff5a70605e6` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 213 | `ur10_comanipulation(2)/scripts/rotation_matrix.py` | script (ROS 1, rospy) | 921 B | 2020-12-23 | `8c0e40c41da2` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 214 | `ur10_comanipulation(2)/scripts/rotation_matrix.pyc` | script (ROS 1, rospy) | 2 KiB | 2020-12-23 | `2ed7cc5f2a47` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 215 | `ur10_comanipulation(2)/scripts/static_forces.py` | script (ROS 1, rospy) | 4 KiB | 2020-12-23 | `f33f01b8b4e1` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 216 | `ur10_comanipulation(2)/scripts/test.py` | script (ROS 1, rospy) | 5 KiB | 2020-12-25 | `e744bd8d6edf` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 217 | `ur10_comanipulation(2)/scripts/test_1.py` | script (ROS 1, rospy) | 2 KiB | 2021-01-06 | `35d76cb1bd14` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 218 | `ur10_comanipulation(2)/scripts/test_copy.py` | script (ROS 1, rospy) | 5 KiB | 2020-12-25 | `a5194c0c9362` | UR10/UR5 MoveIt control, kinematics, static-force tests (Dec 2020-Jan 2021) | imports moveit_commander; UR DH params; replays data_set4 predictions | none | ignore (out of scope) |
| 219 | `ur10_comanipulation(2)/urdf/comanipulation_tool.xacro` | ROS config / mesh / build | 1 KiB | 2020-12-22 | `5b0459f98239` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |
| 220 | `ur10_comanipulation(2)/urdf/ur10_with_tool.urdf` | ROS config / mesh / build | 12 KiB | 2020-12-23 | `16ab44e5bd43` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |
| 221 | `ur10_comanipulation(2)/urdf/ur10_with_tool.xacro` | ROS config / mesh / build | 944 B | 2020-12-22 | `ca3c43d8c79d` | UR10 catkin package files (URDF/xacro, launch, rviz, meshes, CMake) | package.xml `ur10_comanipulation` | none | ignore (out of scope) |

---

## 9. Paper cross-check (`paper/HR_comanipulation_alyacoub.pdf`)

These facts come from the paper text and are relevant to Phases 2–5. Section numbers are the
paper's.

| Topic | What the paper says | Consequence |
|---|---|---|
| Sensors and setup (§5.1) | Schunk FTD-Delta SI-660-60 F/T sensor; VICON with 8 Vantage cameras; Ubuntu 14.04 with ROS-Industrial Indigo; Motoman SDA10D | Use these names in notebook text. No EMG anywhere. |
| Robot name | Text says **SDA10D**; the **Fig. 5 caption says "SDA20D"** | Probably a caption typo. Use SDA10D, per the owner's statement in CLAUDE.md. |
| Splits (§5.2, §6.1) | Fig. 9: D1 trees, D2 validate RF, D3 weights, D4 validate WRF, D5 test. §6.1: "the first four demonstrations are used for training, with the fifth used for validation as an unseen dataset" | Consistent with SPEC §1.4 |
| Weighting description (§4.2) | Text says trees are weighted "according to their RMSE", while Algorithm 4.1 is an LMS update over all trees | Docs should describe it as Algorithm 4.1 (LMS), with a note on the wording. |
| Algorithm 4.1 | Line 4 uses `OR` (the bug already noted in SPEC). Line 9 updates `w_j` only, with **no C0 update**, although Eq. 7 has C0. Line 3 comment reads "x is the number of iterations" (should be k). | Implement the C0 update as in SPEC, with `fit_intercept=True`, and note in the docstring that Alg. 4.1 omits it. |
| Hyperparameters | No α, K_max, C_th, number of trees, max_features or leaf size stated | Rule 6: "chosen for this repo" |
| Rates | No sample rate or control rate stated | See Q8 |
| Online weighting | §5.2: online weighting "has not been explored … remains a topic for future exploration" | Confirms `partial_fit_weights` is an extension. |


## 10. Second pass over `comanipulation/Notebooks` (2026-12-21)

Prompted by the owner ("all info must exist in the notebooks"). Every notebook was re-read, including
saved outputs (GraphLab "Parsed N lines" messages, printed arrays, model summaries).

**Data folders the notebooks load that are not on disk** (searched all of `$HOME` by folder name):

| Folder (as loaded) | Notebook (cell) | Original path in output | Rows parsed (from output) |
|---|---|---|---|
| `trail5` | `Data_analysis-13-03-17_Nope_comp.ipynb` (15) | `ROSbags/moving_object_with_robot_nope/data/` | 11,320 |
| `trail6` | `Data_analysis-13-03-17_Nope_comp-2.ipynb` (15) | same | 18,194 |
| `trail7_15_3_17` | `Data_analysis-15-03-17_Nope_comp.ipynb` (15) | same | 10,961 |
| `trail9_15_3_17` | `Data_analysis-15-03-17_Nope_comp-Copy2.ipynb` (15) | same | 11,823 |
| `trail1_17_3_17_small` | `Data_analysis-15-03-18_Nope.ipynb` (15) | same | 7,415 |
| `VICON_VS_ROBOTbase_trial0_{LW,SWS}_24_02_17` | `Data_analysis.ipynb` (15) | `ROSbags/vicon_rpose_data_21_2_17/data/` | 11,917 (LW) |
| `trial_ali{1,2,3}_hc_31_10_16`, `trial_kathic{4,5}_20_10_16` | `Models_Evaluation_RF_Stochastic_weighting.ipynb` (2) | `ball_balance/huma_ball_balance_hrc/data/` | 1,690 (ali1) |

- The 2017 `trail*` recordings (F/T + VICON, "moving object with robot") are the closest candidates
  to the paper's demonstrations. Their lengths are close to, but not equal to, Table 2
  (10,961 vs 10,967; 11,823 vs 11,707; 7,415 vs 7,494). There are five of them, not ten. None is
  close to Table 3 (3,770–5,640). Not confirmed as paper data; max force and speed cannot be checked
  because the CSVs are absent.
- What those 2017 notebooks compute: a linear-regression VICON→robot-base calibration
  (title "Extract Robot kinematic model using data"; result matrix in `Data_analysis-15-03-17_Nope_comp.ipynb`
  cell 92). No velocity model and no tree weighting.
- The 2020 notebooks (`Data_analysis_comanpuation_19_05_2020*.ipynb`) model tes0–5 with GraphLab
  boosted trees (targets: VICON displacement ×100 per sample, cell 28 and cell 54; train tes0/2/3/4, test tes1,
  cell 62; feature sets F/T and F/T+EMG, cell 63). The `-RF` variant has the same CV grid as 2017,
  and none of them weight trees.
- `boostedTree_RMSE_vs_features`, `LR_RMSE_vs_features`, `RF_RMSE_vs_features` are matplotlib SVGs
  (no extension) from the 2020 EMG study.

**Conclusion, unchanged:** the notebooks hold the method (the WRF weighting code, §4) and the RF CV grid (§5),
but not the paper's ten demonstrations or its results. The most likely source of the human–human
data is the missing `moving_object_with_robot_nope/data/trail*` folders.

## 11. Paper data and code found on the external drive (2026-12-21)

The owner pointed to an external NTFS drive, `/media/aayacoub/7E8FE77B1C6BB988` (466 GB, call it
`$DRIVE`). It is a personal backup that also holds unrelated private material. The search was
**limited to file and folder names** matching the trial patterns. Only the research folders named
below were opened, and they were opened read-only. Nothing on the drive was modified.

Root of the paper material: `$DRIVE/ROS_WS1/ROSbags/moving_object_with_robot/`, with
subfolders `data/`, `notebooks/` and `models/`. It is a copy of the lab PC's
`/home/robo/Desktop/ROS_WS1/ROSbags/moving_object_with_robot/`, the path printed in notebook
outputs. A second copy of the notebooks is at
`$DRIVE/moving_object_with_robot/moving_object_with_robot/notebooks/`. The 2017
`moving_object_with_robot_nope/data/trail*` folders from §10 are also on the drive. They are
VICON→robot calibration data and are **not** the paper demos.

### 11.1 Mapping of paper demonstrations → recordings (confirmed)

Each folder has `_slash_ft_comp_sync.csv` (gravity-compensated F/T, raw NetFT counts),
`_slash_vicon_sync.csv` (VICON `vicon/board/board` pose, m and quaternion),
`_slash_ft_message.csv` (raw F/T at the full sensor rate) and the source `.bag`.

| Paper | Folder under `data/` | Rows | Recorded | Sync rate | Role in legacy notebooks |
|---|---|---|---|---|---|
| HH 1 | `trail0_02_8` | 10,967 | 2017-08-02 | ~200 Hz | RF training |
| HH 2 | `trail1_02_8` | 11,707 | 2017-08-02 | ~200 Hz | WRF weight fitting |
| HH 3 | `trail2_02_8` | 10,894 | 2017-08-02 | ~200 Hz | plots only (`validation_data2`) |
| HH 4 | `trail4_Ali_02_8` | 14,604 | 2017-08-02 | ~200 Hz | WRF step-size selection |
| HH 5 | `trail3_Ali_02_8` | 7,494 | 2017-08-02 | ~200 Hz | **unseen test** |
| HR 1 | `human_robot_demo_18_Sep` | 3,770 | 2017-09-18 | 100 Hz | RF training |
| HR 2 | `human_robot_demo_18_Sep_1` | 5,640 | 2017-09-18 | 100 Hz | WRF weight fitting |
| HR 3 | `human_robot_demo_18_Sep_2` | 4,596 | 2017-09-18 | 100 Hz | plots only |
| HR 4 | `human_robot_demo_18_Sep_5` | 4,272 | 2017-09-18 | 100 Hz | WRF step-size selection |
| HR 5 | `human_robot_demo_18_Sep_3` | 4,780 | 2017-09-18 | 100 Hz | **unseen test** |

`human_robot_demo_18_Sep_4` (4,816 rows) was recorded in the same session but is not used by the
notebooks or the paper. Notebook load order: `Models_Evaluation_RF_Stochastic_weighting_Moving_obj_H-Human.ipynb`
cell 2 and `..._H-Robot.ipynb` cell 2. Roles: cell 34 of each.

### 11.2 Fingerprints: computed vs. paper (exact match)

The paper's statistics come from `get_trails_info` in
`notebooks/Models_Evaluation_RF_Stochastic_weighting_Moving_obj_H-Robot_plots.ipynb` cell 36. That
cell is called in cell 37, and its output is saved as `HR_demos_statestical_info.csv` in cell 39.
The definitions are not the obvious ones:
- **Max force** = √(max Fx² + max Fy² + max Fz²). It uses the *signed* per-axis maxima, possibly
  from different samples, of compensated force × 10⁻⁶ (counts → N).
- **Max speed** = √(max dX² + max dY² + max dZ²) / 0.04. Here dX[i] = X[i−1] − X[i] (m) after the
  `replace_average` outlier filter (th = 1e-5). The divisor **0.04 s is a fixed constant**, although
  the recordings are 200 Hz (HH) and 100 Hz (HR).

Re-implemented faithfully in `tools/triage/fingerprint_paper_demos.py`:

| Paper | Rows | Max force paper → computed [N] | Max speed paper → computed [m/s] |
|---|---|---|---|
| HH1 | 10,967 ✓ | 81.39 → 81.39 | 0.134 → 0.134 |
| HH2 | 11,707 ✓ | 70.25 → 70.25 | 0.126 → 0.126 |
| HH3 | 10,894 ✓ | 72.18 → 72.18 | 0.139 → 0.139 |
| HH4 | 14,604 ✓ | 76.39 → 76.39 | 0.06 → 0.060 |
| HH5 | 7,494 ✓ | 74.96 → 74.96 | 0.066 → 0.066 |
| HR1 | 3,770 ✓ | 211.00 → 211.00 | 0.060 → 0.060 |
| HR2 | 5,640 ✓ | 275.77 → 275.77 | 0.061 → 0.061 |
| HR3 | 4,596 ✓ | 235.81 → 235.81 | 0.061 → 0.061 |
| HR4 | 4,272 ✓ | 294.97 → 294.97 | 0.061 → 0.061 |
| HR5 | 4,780 ✓ | 273.67 → 273.67 | 0.061 → 0.061 |

For comparison, the physically more usual definitions give lower values: max ‖F‖ per sample is
60–67 N (HH) and 154–234 N (HR), and the true speed from timestamps is 0.28–0.64 m/s (HH) and
~0.107 m/s (HR). The table's "Max force" and "Max speed" should therefore be read as the legacy
statistics above. The README and notebooks must say so, and must not silently "correct" them.

### 11.3 The paper's pipeline (from the 2017 notebooks)

Sources: `notebooks/Models_Evaluation_RF_Stochastic_weighting_Moving_obj_H-Human.ipynb` (HH) and
`..._H-Robot.ipynb` / `..._H-Robot_plots.ipynb` (HR). Python 2.7, GraphLab Create 2.1, and
sklearn 0.18 (`min_impurity_split` appears in the reprs). Execution counts are non-monotonic, so
the saved state is the result of out-of-order runs.

| Item | Legacy value | Source (cell) |
|---|---|---|
| Inputs | Fx, Fy, Fz, tx, ty, tz, raw compensated counts, no scaling | H-Human 31 |
| Target (one model per axis) | dX, dY, dZ = X[i−1] − X[i] after `replace_average(th=1e-5)`, × 10³ (mm per sample) | H-Human 13, 38, 41 |
| RF (for WRF) | `GridSearchCV(RandomForestRegressor(), {n_estimators:[10], max_features:[3,6], min_samples_leaf:2..42 step 10})`, default 3-fold, no `random_state`. Chosen: max_features=3; leaf 42/12/22 (x/y/z) in H-Robot | H-Robot 58–65 |
| Larger RF (baseline exploration) | grid n_estimators {50,100,150} → 100/100/50 chosen | H-Human 43–49 |
| WRF design matrix | `[1, h_1(x), …, h_T(x)]` (constant column + per-tree predictions) | H-Human 26, 29 |
| WRF solver | mini-batch SGD `linear_regression_SG`: zeros init, `coef += step/batch * Σ(err·feature)`, seed 1, reshuffle each pass, iterations = passes × ⌊N/batch⌋ | H-Human 27 |
| WRF fit / selection | weights fitted on demo 2. Step size chosen by RMSE on demo 4. Demo 5 = test | H-Human 70, 84, 89 |
| WRF hyper-params (HH) | step 2.1e-5 / 1.9e-5 / 1.85e-5 (x/y/z, selected), batch 10/10/20, passes 1000 | H-Human 70, 84, 89 |
| WRF hyper-params (HR plots) | step 2e-5 batch 14 passes 656 (x); step 1.5e-5 batch 14 passes 650 (y) | H-Robot_plots 65, 76 |
| Evaluation | first 200 test samples dropped (`[200:-1]`, which also drops the last sample). RMSE; **NRMSE = RMSE / (max − min of test target)** (Eq. 9) | H-Robot 61–62 |

### 11.4 Saved results (as printed in the notebooks)

| Notebook (cell) | Test demo | RF NRMSE x / y / z | WRF NRMSE x / y / z |
|---|---|---|---|
| `..._without_emg_Plots.ipynb` (79), file tag `HH_demo` | HH5 | 0.375 / 0.161 / 0.222 | 0.146 / 0.120 / 0.150 |
| `..._H-Robot.ipynb` (62), file tag `HR_demo` | HR5 | 0.120 / 0.181 / 0.270 | 0.103 / 0.142 / 0.237 |
| `..._H-Robot_plots.ipynb` (60), file tag `HR_demo` | HR5 | 0.108 / 0.147 / 0.259 | 0.105 / 0.123 / 0.231 |

These are the likely sources of Fig. 14, though the paper gives no numbers to check against. Two
HR runs with different values exist, and which one went into the figure is unknown.

**Bug in all three evaluation calls:** `perf_bar_plot(..., dZ_rf=rf_dY, ...)` makes the "RF z"
and "WRF z" results use the **y-axis forest** on the z target. The published z-axis bars are
probably affected. This is a gap to report honestly, not something to reproduce.

### 11.5 Consequences for earlier sections

- §3.2 and §6: H1/H2 should be re-read with §11 in mind. The 2017 `moving_object_with_robot` material is the paper's.
- Q2 (data location): answered, see §11.1. Q3 (hyper-parameters): mostly answered by §11.3.
  Q4 (initialisation): legacy used **zeros**, including the constant term. The paper is silent.
- Algorithm 4.1 vs. legacy: the legacy SGD *does* update C₀ (constant column). The batch rule is
  `step/batch × Σ err·h`, with no explicit 2/m factor.
- Split: the legacy split is "train RF on D1, fit weights on D2, select step size on D4, test on
  D5, D3 unused". That is more specific than §6.1 of the paper ("first four for training").
- Not yet read: the 2018 notebooks for the validation scenarios and straight-line tests
  (`Models_Evaluation_WRF_vs_RF_{comanipulation,assembly}_example.ipynb`,
  `..._evaluation_line_reference_trajectory_Human-{Human,Robot}_demo.ipynb`), the recordings
  `RF_*`/`WRF_*` in `data/`, the RF pickles in `notebooks/*_RFmodel*` and `models/`, and the paper's
  LaTeX source and reviewer responses in `$DRIVE/papers_2020/elsarticle-template/`.

### 11.6 Decisions needed from the owner

- **D1. Legacy root.** These files are outside `$WRF_LEGACY_DIR`. Options:
  - (a) set a second read-only root, `WRF_LEGACY_DRIVE=$DRIVE/ROS_WS1/ROSbags/moving_object_with_robot`;
  - (b) the owner copies that folder into `old_files/` themselves.
  Claude will not copy it.
- **D2. Data rights.** Are the 10 demos (128 MB with bags; 65 MB of CSV; **26 MB** for the
  `*_sync.csv` files alone, measured with `du`) publishable with the repo, given SPEC §7? Participants appear
  in folder names (`Ali`).
- **D3. Reproduction target.** Should notebooks 01/02 reproduce the legacy definitions (fixed
  0.04 s, signed per-axis maxima, the `[200:-1]` slice), with the `dZ_rf=rf_dY` bug fixed and the
  difference reported?
- **D4. Hyperparameter defaults.** Should the library defaults use the legacy WRF settings
  (zeros init, batch 10, 1000 passes), labelled with this source, or keep SPEC's 1/T initialisation?
  The paper itself is silent.

### 11.7 Owner decisions (2026-12-21)

| # | Decision |
|---|---|
| Mapping | **Confirmed** (§11.1). |
| D1 | **Copy.** The owner asked Claude to copy `$DRIVE/ROS_WS1/ROSbags/moving_object_with_robot/` (3.2 GB: `data/`, `notebooks/`, `models/`) into `$WRF_LEGACY_DIR/moving_object_with_robot/`. It is copied read-only from the drive and is legacy, so the same rules apply: never modify it, and never unpickle the `*_RFmodel*` pickles in the project environment. |
| D2 | **Use case only.** The co-manipulation data illustrates one application of a generic WRF library. Other applications (e.g. pressure or flow control) may follow. Release of the real data still needs the SPEC §7 checks before anything is committed. |
| D3 | **No paper reproduction.** The notebooks focus on the WRF method and cite the paper. They do not reproduce Tables 2–3 or Fig. 14. SPEC §5 and PLAN Phase 4 were updated. The legacy definitions (§11.2) and the `dZ_rf=rf_dY` bug (§11.4) stay documented here as provenance only. |
| D4 | Not answered. SPEC's default stays (`w = 1/T`, `C0 = 0`, labelled "chosen for this repo, not from the paper"). The legacy zeros initialisation is recorded in §11.3. |

Copy verified 2026-12-21: `$WRF_LEGACY_DIR/moving_object_with_robot/` has 2,066 files and
3,429,908,705 bytes. Its relative paths and file sizes match the drive exactly. SHA-256 matches for
the 20 `*_sync.csv` files of the 10 demos. The per-file table (§8) does not cover these files yet.

### 11.8 Owner decisions (2026-12-21, second round)

| Item | Decision |
|---|---|
| Weight initialisation | **`w = 1/T`, `C0 = 0`** is the library default (owner-chosen; the paper is silent; legacy used zeros). |
| Data release | **The owner approves publishing the co-manipulation data** with the repo as a use-case dataset. Packaging (sample vs. full, Git LFS or archive, files > 10 MB) is settled in Phase 3. |
| Phase 1 | Go-ahead given. |

### 11.9 Grouped file table for `moving_object_with_robot/` (copied from the drive)

Generated by `tools/triage/folder_summary.py`, one row per sub-folder, instead of 2,066 single-file rows.

What each group is and what to do with it:
- **Port (use-case data):** `data/trail{0,1,2}_02_8`, `data/trail{3,4}_Ali_02_8` (HH 1–5) and
  `data/human_robot_demo_18_Sep{,_1,_2,_3,_5}` (HR 1–5). Only the `*_sync.csv` files are needed.
- **Reference only:** `notebooks/*.ipynb` (the legacy analysis, §11.3–11.4), and `data/*` from other
  sessions (2017 trials, `RF_*` and `WRF_*` validation and evaluation recordings, `human_human_*`,
  `human_move_*`, `Rot_*`). None of these feed the library.
- **Never load:** `notebooks/*_RFmodel*/` and `models/*` hold pickles from sklearn 0.18 (rule 7).
- **Ignore:** `*.png` and `*.svg` figures, `.ipynb_checkpoints/`, and the `.bag` files (the CSVs are
  their exports).

| Folder | Files | Size | Extensions | Newest |
|---|---|---|---|---|
| `moving_object_with_robot/data` | 30 | 134.2 MB | .bag×28, .csv×1, .py×1 | 2017-10-25 |
| `moving_object_with_robot/data/2017-08-14-15-58-20` | 2 | 2.9 MB | .bag×1, .csv×1 | 2017-08-14 |
| `moving_object_with_robot/data/LR_move_24_03` | 4 | 12.0 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/PullPush_move_24_03` | 4 | 32.4 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/RF_HH_Moving_obj_01` | 7 | 13.8 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HH_Moving_obj_02` | 7 | 8.7 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HH_Moving_obj_03` | 7 | 23.6 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HH_Moving_obj_04` | 7 | 6.6 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HH_Moving_obj_05` | 7 | 8.8 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HH_Moving_obj_06` | 7 | 6.8 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HH_Moving_obj_07` | 7 | 6.2 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HHdemo_assembly_0` | 7 | 37.3 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HHdemo_assembly_1` | 7 | 14.8 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HHdemo_assembly_2` | 7 | 20.8 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HHdemo_assembly_3` | 7 | 9.3 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HHdemo_assembly_4` | 7 | 7.9 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HHdemo_assembly_5` | 7 | 6.2 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HHdemo_assembly_6` | 7 | 6.5 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HHdemo_assembly_7` | 7 | 8.2 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HR_Moving_obj_01` | 7 | 12.9 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HR_Moving_obj_02` | 7 | 11.6 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HR_Moving_obj_03` | 7 | 14.9 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HR_Moving_obj_05` | 7 | 6.5 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HR_Moving_obj_06` | 7 | 7.1 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HR_Moving_obj_07` | 7 | 7.6 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HR_Moving_obj_08` | 7 | 5.9 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/RF_HRdemo_assembly_0` | 7 | 28.8 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HRdemo_assembly_1` | 7 | 10.7 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HRdemo_assembly_2` | 7 | 26.3 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HRdemo_assembly_4` | 7 | 27.6 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HRdemo_assembly_6` | 7 | 27.3 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HRdemo_assembly_7` | 7 | 11.1 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HRdemo_assembly_8` | 7 | 15.9 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_HRdemo_assembly_9` | 7 | 9.4 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/RF_evaluation00_combined` | 3 | 22.1 MB | .csv×2, .bag×1 | 2017-09-04 |
| `moving_object_with_robot/data/RF_evaluation00_x` | 3 | 6.0 MB | .csv×2, .bag×1 | 2017-09-04 |
| `moving_object_with_robot/data/RF_evaluation00_y` | 3 | 12.2 MB | .csv×2, .bag×1 | 2017-09-04 |
| `moving_object_with_robot/data/RF_evaluation00_z` | 3 | 3.7 MB | .csv×2, .bag×1 | 2017-09-04 |
| `moving_object_with_robot/data/RF_human_human_demo_x0` | 8 | 1.9 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_x1` | 8 | 1.9 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_x2` | 8 | 1.7 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_x3` | 8 | 2.1 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_x4` | 8 | 2.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_x5` | 8 | 1.7 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_y0` | 8 | 7.4 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_y1` | 8 | 7.5 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_y2` | 8 | 10.3 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_y3` | 8 | 19.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_y4` | 8 | 8.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_z0` | 8 | 5.4 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_z1` | 8 | 6.9 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_z2` | 8 | 3.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_z3` | 8 | 3.3 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_z4` | 8 | 6.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_z5` | 8 | 2.0 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_human_demo_z6` | 8 | 4.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_x0` | 8 | 2.4 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_x1` | 8 | 2.0 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_x2` | 8 | 2.7 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_x3` | 8 | 2.3 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_x4` | 8 | 2.7 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_y0` | 8 | 2.8 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_y1` | 8 | 3.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_y2` | 8 | 3.4 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_y3` | 8 | 2.9 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_y4` | 8 | 3.8 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_z0` | 8 | 4.6 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_z1` | 8 | 2.8 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_z2` | 8 | 5.0 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_z3` | 8 | 3.3 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/RF_human_robo_demo_z4` | 8 | 5.4 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/Rot_B_move_s_3_04` | 4 | 4.8 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/Rot_D_move_s_3_04` | 4 | 4.9 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/Rot_F_move_s_3_04` | 4 | 5.0 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/Rot_L_move_s_3_04` | 4 | 3.4 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/Rot_R_move_s_3_04` | 4 | 3.8 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/Rot_RotAntiClock_move_s_3_04` | 4 | 4.8 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/Rot_RotClock_move_s_3_04` | 4 | 4.9 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/Rot_U_move_s_3_04` | 4 | 4.7 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/Rot_anticlock_move_3_04` | 2 | 373.0 MB | .bag×1, .csv×1 | 2017-04-03 |
| `moving_object_with_robot/data/UD_move_24_03` | 4 | 9.1 MB | .csv×3, .bag×1 | 2017-04-03 |
| `moving_object_with_robot/data/WRF2_human_human_Y0` | 8 | 3.9 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Y1` | 8 | 2.6 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Y2` | 8 | 3.1 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Y3` | 8 | 3.1 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Y4` | 8 | 4.0 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Z0` | 8 | 3.0 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Z1` | 8 | 2.9 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Z2` | 8 | 3.4 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Z3` | 8 | 3.4 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF2_human_human_Z4` | 8 | 639.8 kB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HH_Moving_obj_01` | 7 | 8.3 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HH_Moving_obj_02` | 7 | 7.8 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HH_Moving_obj_03` | 7 | 8.3 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HH_Moving_obj_04` | 7 | 8.2 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HH_Moving_obj_05` | 7 | 6.9 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly0` | 8 | 40.1 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly1` | 8 | 31.9 MB | .csv×7, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly1_new` | 7 | 5.8 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly2` | 7 | 16.7 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly2_new` | 7 | 7.4 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly3_new` | 7 | 5.1 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly4` | 7 | 9.8 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly4_new` | 7 | 8.7 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly5_new` | 7 | 77.7 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly6_new` | 7 | 6.7 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly_10` | 7 | 8.8 MB | .csv×6, .bag×1 | 2017-10-06 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly_11` | 7 | 7.7 MB | .csv×6, .bag×1 | 2017-10-06 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly_12` | 7 | 7.2 MB | .csv×6, .bag×1 | 2017-10-06 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly_4` | 7 | 7.0 MB | .csv×6, .bag×1 | 2017-10-06 |
| `moving_object_with_robot/data/WRF_HHdemo_assembly_9` | 7 | 8.9 MB | .csv×6, .bag×1 | 2017-10-06 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_01` | 7 | 9.1 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_02` | 7 | 10.5 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_03` | 7 | 8.8 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_04` | 7 | 11.4 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_05` | 7 | 10.8 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_06` | 7 | 6.3 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_07` | 7 | 6.5 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_08` | 7 | 11.4 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HR_Moving_obj_09` | 7 | 11.1 MB | .csv×6, .bag×1 | 2017-10-22 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly0` | 7 | 26.8 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly1` | 7 | 20.9 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly2` | 7 | 41.5 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly3` | 7 | 16.4 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly4` | 7 | 12.2 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly5` | 7 | 16.3 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly6` | 7 | 16.1 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly7` | 7 | 25.4 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly8` | 7 | 16.7 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly9` | 7 | 16.2 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_HRdemo_assembly_simon` | 7 | 38.1 MB | .csv×6, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/WRF_evaluation00_combined` | 3 | 19.5 MB | .csv×2, .bag×1 | 2017-09-04 |
| `moving_object_with_robot/data/WRF_evaluation00_x` | 8 | 4.3 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_xy` | 8 | 6.8 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_xy_0` | 8 | 7.4 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_xy_1` | 8 | 6.4 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_xy_2` | 8 | 6.1 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_y` | 8 | 4.2 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_yz_0` | 8 | 7.5 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_yz_1` | 8 | 5.6 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_yz_2` | 8 | 7.3 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation00_z` | 8 | 5.8 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation01_combined` | 3 | 29.4 MB | .csv×2, .bag×1 | 2017-09-05 |
| `moving_object_with_robot/data/WRF_evaluation01_vs_ref` | 8 | 44.9 MB | .csv×7, .bag×1 | 2017-09-07 |
| `moving_object_with_robot/data/WRF_evaluation02_vs_ref` | 8 | 18.3 MB | .csv×7, .bag×1 | 2017-09-07 |
| `moving_object_with_robot/data/WRF_evaluation03_vs_ref` | 8 | 39.1 MB | .csv×7, .bag×1 | 2017-09-07 |
| `moving_object_with_robot/data/WRF_evaluation04_combined` | 8 | 21.7 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation04_vs_ref` | 8 | 6.4 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation04_x` | 8 | 5.9 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_x1` | 8 | 6.6 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_x2` | 8 | 6.5 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_x3` | 8 | 5.1 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_x4` | 8 | 5.3 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_x5` | 8 | 4.6 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_xz_0` | 8 | 7.9 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation04_xz_1` | 8 | 7.3 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation04_xz_2` | 8 | 7.1 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation04_xz_3` | 8 | 6.1 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation04_y0` | 8 | 5.6 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_y1` | 8 | 5.4 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_y2` | 8 | 4.5 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_y3` | 8 | 5.4 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_y4` | 8 | 4.9 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_y5` | 8 | 5.4 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_y6` | 8 | 6.6 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_y7` | 8 | 4.9 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_yz_2` | 8 | 6.1 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation04_yz_3` | 8 | 6.7 MB | .csv×7, .bag×1 | 2017-09-09 |
| `moving_object_with_robot/data/WRF_evaluation04_z0` | 8 | 5.6 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z1` | 8 | 6.9 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z10` | 8 | 5.7 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z12` | 8 | 6.3 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z13` | 8 | 5.7 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z2` | 8 | 6.8 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z3` | 8 | 6.9 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z4` | 8 | 6.3 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z5` | 8 | 6.5 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z6` | 8 | 7.8 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z7` | 8 | 7.3 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z8` | 8 | 6.8 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_evaluation04_z9` | 8 | 5.9 MB | .csv×7, .bag×1 | 2017-09-11 |
| `moving_object_with_robot/data/WRF_human_robo_demo_x0` | 8 | 2.4 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_x1` | 8 | 2.4 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_x2` | 8 | 2.3 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_x3` | 8 | 2.4 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_y0` | 8 | 2.7 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_y1` | 8 | 4.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_y2` | 8 | 2.1 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_y3` | 8 | 3.6 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_y4` | 8 | 2.8 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_y5` | 8 | 3.9 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_z0` | 8 | 2.6 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_z1` | 8 | 2.8 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_z2` | 8 | 3.1 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_z3` | 8 | 3.1 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/WRF_human_robo_demo_z4` | 8 | 3.2 MB | .csv×7, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/complete_7_4_17` | 4 | 35.5 MB | .csv×3, .bag×1 | 2017-04-07 |
| `moving_object_with_robot/data/dicrete_models` | 153 | 236.2 MB | .csv×108, .bag×44, .py×1 | 2017-04-03 |
| `moving_object_with_robot/data/human_human_x` | 4 | 1.7 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_x1` | 4 | 1.1 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_x3` | 4 | 781.6 kB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_x4` | 4 | 936.9 kB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_x5` | 4 | 897.2 kB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_x6` | 4 | 1.1 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_y0` | 4 | 1.5 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_y1` | 4 | 1.5 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_y2` | 4 | 1.6 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_y3` | 4 | 1.3 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_y4` | 4 | 1.2 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_y5` | 4 | 911.1 kB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_z0` | 4 | 1.1 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_z1` | 4 | 1.1 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_z3` | 4 | 1.5 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_z4` | 4 | 1.1 MB | .csv×3, .bag×1 | 2017-09-25 |
| `moving_object_with_robot/data/human_human_z5` | 4 | 2.2 MB | .csv×3, .bag×1 | 2017-10-04 |
| `moving_object_with_robot/data/human_move_x0` | 4 | 3.1 MB | .csv×3, .bag×1 | 2017-09-12 |
| `moving_object_with_robot/data/human_move_x1` | 4 | 1.8 MB | .csv×3, .bag×1 | 2017-09-12 |
| `moving_object_with_robot/data/human_move_x2` | 4 | 2.1 MB | .csv×3, .bag×1 | 2017-09-12 |
| `moving_object_with_robot/data/human_move_y0` | 4 | 2.0 MB | .csv×3, .bag×1 | 2017-09-12 |
| `moving_object_with_robot/data/human_move_y1` | 4 | 1.4 MB | .csv×3, .bag×1 | 2017-09-12 |
| `moving_object_with_robot/data/human_move_z0` | 4 | 2.6 MB | .csv×3, .bag×1 | 2017-09-12 |
| `moving_object_with_robot/data/human_move_z1` | 4 | 1.7 MB | .csv×3, .bag×1 | 2017-09-12 |
| `moving_object_with_robot/data/human_move_z3` | 4 | 1.4 MB | .csv×3, .bag×1 | 2017-09-12 |
| `moving_object_with_robot/data/human_robot_demo_18_Sep` | 4 | 8.7 MB | .csv×3, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/human_robot_demo_18_Sep_1` | 4 | 12.7 MB | .csv×3, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/human_robot_demo_18_Sep_2` | 4 | 10.6 MB | .csv×3, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/human_robot_demo_18_Sep_3` | 4 | 11.0 MB | .csv×3, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/human_robot_demo_18_Sep_4` | 4 | 11.0 MB | .csv×3, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/human_robot_demo_18_Sep_5` | 4 | 9.8 MB | .csv×3, .bag×1 | 2017-09-18 |
| `moving_object_with_robot/data/reference_trajectory` | 5 | 913.5 kB | .csv×4, .bag×1 | 2017-09-07 |
| `moving_object_with_robot/data/trail0_02_8` | 4 | 15.9 MB | .csv×3, .bag×1 | 2017-08-02 |
| `moving_object_with_robot/data/trail1` | 4 | 6.1 MB | .csv×3, .bag×1 | 2017-03-03 |
| `moving_object_with_robot/data/trail1_02_8` | 4 | 16.9 MB | .csv×3, .bag×1 | 2017-08-02 |
| `moving_object_with_robot/data/trail2` | 4 | 3.3 MB | .csv×3, .bag×1 | 2017-03-03 |
| `moving_object_with_robot/data/trail2_02_8` | 4 | 15.8 MB | .csv×3, .bag×1 | 2017-08-02 |
| `moving_object_with_robot/data/trail3` | 4 | 5.1 MB | .csv×3, .bag×1 | 2017-03-03 |
| `moving_object_with_robot/data/trail3_Ali_02_8` | 4 | 10.9 MB | .csv×3, .bag×1 | 2017-08-02 |
| `moving_object_with_robot/data/trail4` | 4 | 5.2 MB | .csv×3, .bag×1 | 2017-03-03 |
| `moving_object_with_robot/data/trail4_Ali_02_8` | 4 | 21.2 MB | .csv×3, .bag×1 | 2017-08-02 |
| `moving_object_with_robot/data/trail5` | 4 | 5.2 MB | .csv×3, .bag×1 | 2017-03-03 |
| `moving_object_with_robot/data/trail_14_03` | 4 | 40.0 MB | .csv×3, .bag×1 | 2017-03-14 |
| `moving_object_with_robot/data/trail_14_03_simple` | 4 | 7.1 MB | .csv×3, .bag×1 | 2017-03-14 |
| `moving_object_with_robot/data/trail_16_03` | 4 | 35.9 MB | .csv×3, .bag×1 | 2017-03-16 |
| `moving_object_with_robot/data/trail_16_03_simple` | 4 | 18.9 MB | .csv×3, .bag×1 | 2017-03-16 |
| `moving_object_with_robot/data/trail_1_31_7` | 4 | 8.1 MB | .csv×3, .bag×1 | 2017-07-31 |
| `moving_object_with_robot/data/trail_1_7_4_17` | 4 | 34.1 MB | .csv×3, .bag×1 | 2017-04-07 |
| `moving_object_with_robot/data/trail_2_31_7` | 4 | 10.1 MB | .csv×3, .bag×1 | 2017-07-31 |
| `moving_object_with_robot/data/trail_2_7_4_17` | 4 | 32.8 MB | .csv×3, .bag×1 | 2017-04-07 |
| `moving_object_with_robot/data/trail_3_7_4_17` | 4 | 28.5 MB | .csv×3, .bag×1 | 2017-04-07 |
| `moving_object_with_robot/data/trail_4_7_4_17` | 4 | 36.4 MB | .csv×3, .bag×1 | 2017-04-07 |
| `moving_object_with_robot/models/dRx_RFmodel_14_3` | 1 | 257.7 kB | .pkl_14_3×1 | 2017-03-14 |
| `moving_object_with_robot/models/dRx_RFmodel_14_3_f` | 1 | 203.9 kB | .pkl_14_3×1 | 2017-03-14 |
| `moving_object_with_robot/models/dRy_RFmodel_14_3` | 1 | 679.3 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dRy_RFmodel_14_3_f` | 1 | 41.8 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dRz_RFmodel_14_3` | 1 | 197.4 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dRz_RFmodel_14_3_f` | 1 | 259.1 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dX_RFmodel_12_4_f` | 1 | 2.2 MB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/models/dX_RFmodel_14_3` | 1 | 108.9 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dX_RFmodel_14_3_f` | 1 | 41.0 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dY_RFmodel_12_4_f` | 1 | 2.2 MB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/models/dY_RFmodel_14_3` | 1 | 48.4 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dY_RFmodel_14_3_f` | 1 | 41.6 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dz_RFmodel_12_4_f` | 1 | 7.9 MB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/models/dz_RFmodel_14_3` | 1 | 150.5 kB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/models/dz_RFmodel_14_3_f` | 1 | 4.4 MB | .pkl×1 | 2017-03-14 |
| `moving_object_with_robot/notebooks` | 136 | 57.8 MB | .svg×41, .ipynb×40, .png×34, (none)×9, .jpg×5, .csv×5, .pyx×1, .pkl×1 | 2018-08-12 |
| `moving_object_with_robot/notebooks/.ipynb_checkpoints` | 37 | 50.9 MB | .ipynb×37 | 2018-08-12 |
| `moving_object_with_robot/notebooks/dRx_RFmodel` | 1 | 634.5 kB | .pkl×1 | 2017-03-10 |
| `moving_object_with_robot/notebooks/dRx_RFmodel_10_4_f` | 1 | 2.2 MB | .pkl×1 | 2017-04-10 |
| `moving_object_with_robot/notebooks/dRx_RFmodel_13_4_Single_f` | 1 | 159.9 kB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/notebooks/dRx_RFmodel_16_03` | 1 | 1.2 MB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dRx_RFmodel_16_03_s` | 1 | 196.7 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dRx_RFmodel_24_03_f` | 1 | 33.4 MB | .pkl×1 | 2017-03-27 |
| `moving_object_with_robot/notebooks/dRx_RFmodel_31_7_Single_f` | 1 | 119.0 kB | .pkl×1 | 2017-07-31 |
| `moving_object_with_robot/notebooks/dRx_RFmodel_4_4_17_s` | 1 | 427.9 kB | .pkl×1 | 2017-04-04 |
| `moving_object_with_robot/notebooks/dRx_RFmodel_7_4_f` | 1 | 160.6 kB | .pkl×1 | 2017-04-07 |
| `moving_object_with_robot/notebooks/dRy_RFmodel` | 1 | 127.9 kB | .pkl×1 | 2017-03-10 |
| `moving_object_with_robot/notebooks/dRy_RFmodel_10_4_f` | 1 | 2.2 MB | .pkl×1 | 2017-04-10 |
| `moving_object_with_robot/notebooks/dRy_RFmodel_13_4_Single_f` | 1 | 207.8 kB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/notebooks/dRy_RFmodel_16_03` | 1 | 968.0 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dRy_RFmodel_16_03_s` | 1 | 527.7 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dRy_RFmodel_24_03_f` | 1 | 33.3 MB | .pkl×1 | 2017-03-27 |
| `moving_object_with_robot/notebooks/dRy_RFmodel_31_7_Single_f` | 1 | 60.3 kB | .pkl×1 | 2017-07-31 |
| `moving_object_with_robot/notebooks/dRy_RFmodel_4_4_17_s` | 1 | 431.9 kB | .pkl×1 | 2017-04-04 |
| `moving_object_with_robot/notebooks/dRy_RFmodel_7_4_f` | 1 | 160.5 kB | .pkl×1 | 2017-04-07 |
| `moving_object_with_robot/notebooks/dRz_RFmodel` | 1 | 257.0 kB | .pkl×1 | 2017-03-10 |
| `moving_object_with_robot/notebooks/dRz_RFmodel_10_4_f` | 1 | 2.2 MB | .pkl×1 | 2017-04-10 |
| `moving_object_with_robot/notebooks/dRz_RFmodel_13_4_Single_f` | 1 | 802.9 kB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/notebooks/dRz_RFmodel_16_03` | 1 | 967.7 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dRz_RFmodel_16_03_s` | 1 | 212.0 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dRz_RFmodel_24_03_f` | 1 | 33.4 MB | .pkl×1 | 2017-03-27 |
| `moving_object_with_robot/notebooks/dRz_RFmodel_31_7_Single_f` | 1 | 79.9 kB | .pkl×1 | 2017-07-31 |
| `moving_object_with_robot/notebooks/dRz_RFmodel_4_4_17_s` | 1 | 465.9 kB | .pkl×1 | 2017-04-04 |
| `moving_object_with_robot/notebooks/dRz_RFmodel_7_4_f` | 1 | 209.2 kB | .pkl×1 | 2017-04-07 |
| `moving_object_with_robot/notebooks/dX_RFmodel` | 1 | 636.7 kB | .pkl×1 | 2017-03-10 |
| `moving_object_with_robot/notebooks/dX_RFmodel_02_8_f` | 1 | 2.5 MB | .pkl×1 | 2017-08-02 |
| `moving_object_with_robot/notebooks/dX_RFmodel_10_4_f` | 1 | 858.4 kB | .pkl×1 | 2017-04-11 |
| `moving_object_with_robot/notebooks/dX_RFmodel_11_4_f` | 1 | 590.5 kB | .pkl×1 | 2017-04-11 |
| `moving_object_with_robot/notebooks/dX_RFmodel_12_8_f` | 1 | 168.3 kB | .pkl×1 | 2017-08-14 |
| `moving_object_with_robot/notebooks/dX_RFmodel_13_4_Singl_f` | 1 | 161.8 kB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/notebooks/dX_RFmodel_16_03` | 1 | 663.6 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dX_RFmodel_16_03_s` | 1 | 274.4 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dX_RFmodel_24_03_f` | 1 | 318.7 kB | .pkl×1 | 2017-03-27 |
| `moving_object_with_robot/notebooks/dX_RFmodel_31_7_Singl_f` | 1 | 80.0 kB | .pkl×1 | 2017-07-31 |
| `moving_object_with_robot/notebooks/dX_RFmodel_4_4_17_s` | 1 | 36.0 kB | .pkl×1 | 2017-04-04 |
| `moving_object_with_robot/notebooks/dX_RFmodel_7_4_f` | 1 | 321.3 kB | .pkl×1 | 2017-04-07 |
| `moving_object_with_robot/notebooks/dX_RFmodel_human_robo_demo` | 1 | 784.9 kB | .pkl×1 | 2017-09-18 |
| `moving_object_with_robot/notebooks/dX_RFmodel_human_robo_demo_l` | 1 | 63.0 kB | .pkl×1 | 2017-09-18 |
| `moving_object_with_robot/notebooks/dY_RFmodel` | 1 | 365.4 kB | .pkl×1 | 2017-03-10 |
| `moving_object_with_robot/notebooks/dY_RFmodel_02_8_f` | 1 | 846.4 kB | .pkl×1 | 2017-08-02 |
| `moving_object_with_robot/notebooks/dY_RFmodel_10_4_f` | 1 | 860.8 kB | .pkl×1 | 2017-04-11 |
| `moving_object_with_robot/notebooks/dY_RFmodel_11_4_f` | 1 | 453.6 kB | .pkl×1 | 2017-04-11 |
| `moving_object_with_robot/notebooks/dY_RFmodel_12_8_f` | 1 | 3.9 MB | .pkl×1 | 2017-08-14 |
| `moving_object_with_robot/notebooks/dY_RFmodel_13_4_Singl_f` | 1 | 324.8 kB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/notebooks/dY_RFmodel_16_03` | 1 | 189.8 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dY_RFmodel_16_03_s` | 1 | 675.6 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dY_RFmodel_24_03_f` | 1 | 169.2 kB | .pkl×1 | 2017-03-27 |
| `moving_object_with_robot/notebooks/dY_RFmodel_31_7_Singl_f` | 1 | 2.7 MB | .pkl×1 | 2017-07-31 |
| `moving_object_with_robot/notebooks/dY_RFmodel_4_4_17_s` | 1 | 10.4 kB | .pkl×1 | 2017-04-04 |
| `moving_object_with_robot/notebooks/dY_RFmodel_7_4_f` | 1 | 162.2 kB | .pkl×1 | 2017-04-07 |
| `moving_object_with_robot/notebooks/dY_RFmodel_human_robo_demo` | 1 | 609.9 kB | .pkl×1 | 2017-09-18 |
| `moving_object_with_robot/notebooks/dY_RFmodel_human_robo_demo_l` | 1 | 79.0 kB | .pkl×1 | 2017-09-18 |
| `moving_object_with_robot/notebooks/dz_RFmodel` | 1 | 191.6 kB | .pkl×1 | 2017-03-10 |
| `moving_object_with_robot/notebooks/dz_RFmodel_02_8_f` | 1 | 1.7 MB | .pkl×1 | 2017-08-02 |
| `moving_object_with_robot/notebooks/dz_RFmodel_10_4_f` | 1 | 790.2 kB | .pkl×1 | 2017-04-11 |
| `moving_object_with_robot/notebooks/dz_RFmodel_11_4_f` | 1 | 434.7 kB | .pkl×1 | 2017-04-11 |
| `moving_object_with_robot/notebooks/dz_RFmodel_12_8_f` | 1 | 171.0 kB | .pkl×1 | 2017-08-14 |
| `moving_object_with_robot/notebooks/dz_RFmodel_13_4_Singl_f` | 1 | 212.9 kB | .pkl×1 | 2017-04-13 |
| `moving_object_with_robot/notebooks/dz_RFmodel_16_03` | 1 | 377.2 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dz_RFmodel_16_03_s` | 1 | 205.5 kB | .pkl×1 | 2017-03-16 |
| `moving_object_with_robot/notebooks/dz_RFmodel_24_03_f` | 1 | 843.4 kB | .pkl×1 | 2017-03-27 |
| `moving_object_with_robot/notebooks/dz_RFmodel_31_7_Singl_f` | 1 | 61.3 kB | .pkl×1 | 2017-07-31 |
| `moving_object_with_robot/notebooks/dz_RFmodel_4_4_17_s` | 1 | 35.3 kB | .pkl×1 | 2017-04-04 |
| `moving_object_with_robot/notebooks/dz_RFmodel_7_4_f` | 1 | 162.7 kB | .pkl×1 | 2017-04-07 |
| `moving_object_with_robot/notebooks/dz_RFmodel_human_robo_demo` | 1 | 1.2 MB | .pkl×1 | 2017-09-18 |
| `moving_object_with_robot/notebooks/dz_RFmodel_human_robo_demo_l` | 1 | 112.9 kB | .pkl×1 | 2017-09-18 |
| `moving_object_with_robot/notebooks/motionmode_RFmodel_03_04_17` | 1 | 1.2 MB | .pkl×1 | 2017-04-03 |
| `moving_object_with_robot/notebooks/motionmode_RFmodel_03_04_17_T` | 1 | 2.6 MB | .pkl×1 | 2017-04-04 |
| `moving_object_with_robot/notebooks/motionmode_RFmodel_04_03_17` | 1 | 1.5 MB | .pkl×1 | 2017-04-03 |
| `moving_object_with_robot/notebooks/motionmode_RFmodel_17_03` | 1 | 48.5 MB | .pkl×1 | 2017-03-17 |
| `moving_object_with_robot/notebooks/motionmode_RFmodel_17_03_s` | 1 | 36.5 MB | .pkl×1 | 2017-03-24 |
| `moving_object_with_robot/notebooks/motionmode_RFmodel_17_03_s1` | 1 | 1.8 MB | .pkl×1 | 2017-03-24 |
| `moving_object_with_robot/notebooks/motionmode_RFmodel_24_03_s1` | 1 | 2.4 MB | .pkl×1 | 2017-03-24 |
| **Total** | **2066** | **3.4 GB** | | |

### 11.10 Phase 3 conversion (2026-12-21)

`notebooks/_support/convert_legacy.py` reads the `*_sync.csv` pairs of the 10 demos (§11.1) and
writes `data/processed/` and `data/sample/`. Re-computed from the converted files with the legacy
definitions (§11.2), max force matches Tables 2–3 exactly for all 10 demos. New findings, documented
in `data/README.md`:
- The legacy code never scaled **torque**. The repo assumes the same 10⁻⁶ counts-per-unit as force.
- The **HH VICON header stamps jitter**: the 1st–99th percentile interval is 2.7–7.3 ms around 5 ms.
  Velocity therefore uses the mean sample interval.
- **HH4** (`trail4_Ali_02_8`), row 8,961: its stamp is 0.19 ms earlier than the previous one. The
  position is in sequence, so the row order is kept.
- The physical board speed in HR is about 0.1 m/s, against the paper's 0.06 m/s "max speed"
  (legacy fixed 0.04 s divisor, §11.2).
