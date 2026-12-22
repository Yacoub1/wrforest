# SPEC — wrforest

**Scope (owner decision, 2026-12-21).** `wrforest` is a generic WRF regressor: trainable on any
tabular data and usable in any application. Human–robot co-manipulation (force/torque → velocity) is
**one use case**, shown in the notebooks. Later applications may include, for example, pressure or
flow control in nonlinear processes. The repo focuses on the WRF method, not on reproducing the
paper's numbers. The paper is cited as the method's origin.

## 1. Method (from the paper)

### 1.1 Problem (paper §2, Eq. 4–5)
Map a 6-D wrench to a 3-D Cartesian velocity:

    X_i = [Fx, Fy, Fz, Tx, Ty, Tz]_i  →  Y_i = [vx, vy, vz]_i,   X ∈ R^{N×6}, Y ∈ R^{N×3}

The paper trains **one model per output axis** (R^6 → R^1). In the library this is generalised to
any `X ∈ R^{N×d}`, `y ∈ R^N` or `R^{N×k}`.

### 1.2 Random Forest (paper §4.1, Eq. 6)
Standard bagged regression forest; prediction is the mean of the tree outputs. Use
`sklearn.ensemble.RandomForestRegressor` — do not reimplement trees.

### 1.3 Weighted Random Forest (paper §4.2, Eq. 7–8, Algorithm 4.1)
After the forest is trained, each tree gets a weight, learned on a **separate dataset**:

    P*(x) = Σ_{j=1..T} w_j · h_j(x) + C0                       (Eq. 7)
    J(W)  = ½ (Y − W H(X))ᵀ (Y − W H(X))                       (Eq. 8; the "H" superscript in the
                                                                 paper is a transpose for real data)

Weights are fitted by stochastic gradient descent (LMS) over the tree-prediction matrix
`H(X) ∈ R^{N×T}` (column j = predictions of tree j):

    for each epoch k ≤ K_max, stop early if J(W) ≤ C_th:
        for each sample i (shuffled):
            e_i = y_i − (w · h(x_i) + C0)
            w  ← w  + α e_i h(x_i)
            C0 ← C0 + α e_i

**Known issue in the paper's pseudo-code:** line 4 reads `while k ≤ K_max OR J(W) ≤ C_th`. The
intended condition is `while k ≤ K_max AND J(W) > C_th`. Implement the intended version and note it
in the docstring.

**Not specified by the paper — decide from legacy code, otherwise choose and document:**
- weight initialisation: `w = 1/T`, `C0 = 0`, so WRF starts exactly at RF (owner decision 2026-12-21; chosen for this repo, not from the paper),
- α, K_max, C_th, shuffling, whether weights are constrained (paper: unconstrained),
- forest hyperparameters (n_estimators, max_features, min_samples_leaf, max_depth).

### 1.4 Data roles (paper §5.2, Fig. 9)
Five demonstrations per source (human–human "HH", human–robot "HR"):
D1 train trees · D2 validate/tune RF · D3 fit tree weights · D4 validate/tune WRF · D5 unseen test.
Splits are **by demonstration**, never by random rows (samples are autocorrelated in time).

### 1.5 Metric (paper Eq. 9–10)
    NRMSE = sqrt(MSE) / (y_max − y_min)     computed per output axis on the test set.

## 2. Public API

```python
from wrforest import WeightedRandomForestRegressor, nrmse

class WeightedRandomForestRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators: int = 100,
        *,
        forest_params: dict | None = None,        # passed to RandomForestRegressor
        multioutput: Literal["separate", "shared"] = "separate",  # "separate" = paper (one forest per axis)
        weight_solver: Literal["lms", "lstsq", "nnls"] = "lms",   # "lms" = paper; others are extensions
        learning_rate: float | Literal["auto"] = "auto",  # α; "auto" = 1/max‖[h(x),1]‖² (owner, 2026-12-21)
        max_iter: int = 100,                      # K_max (epochs)
        tol: float = 0.0,                         # C_th
        fit_intercept: bool = True,               # C0
        alpha_ridge: float = 0.0,                 # extension: ½λ‖w − w_ref‖², every solver (2026-12-22)
        ridge_target: Literal["zero", "uniform"] = "zero",  # extension: w_ref = 0 or 1/T (2026-12-22)
        learning_rate_decay: float = 0.0,         # extension: LMS step α/(1 + d(k−1)) (2026-12-22)
        weight_fraction: float = 0.3,             # used only if no X_weight is given
        shuffle: bool = True,
        random_state: int | None = None,
    ): ...

    def fit(self, X, y, *, X_weight=None, y_weight=None) -> Self
        # trains trees on (X, y); fits weights on (X_weight, y_weight).
        # If X_weight is None: holds out the LAST `weight_fraction` of rows (contiguous, not random)
        # and warns that a separate dataset is recommended (paper §4.2).
    def fit_weights(self, X, y) -> Self           # re-fit weights on a fitted forest
    def partial_fit_weights(self, X, y) -> Self   # one LMS pass; extension enabling online weighting
                                                  # (the paper's stated future work)
    @classmethod
    def from_forest(cls, forest: RandomForestRegressor, **kwargs) -> Self   # wrap a prefit forest
    def predict(self, X) -> ndarray
    def predict_trees(self, X) -> ndarray         # H(X), shape (n_samples, n_outputs, n_estimators)

    # fitted attributes
    forests_: list[RandomForestRegressor]         # len == n_outputs ("separate") or 1 ("shared")
    weights_: ndarray                             # (n_outputs, n_estimators)
    intercept_: ndarray                           # (n_outputs,)
    weight_history_: list[float]                  # J(W) at the start, then per epoch (convergence plots)
    n_iter_: int                                  # epochs run; added in Phase 2 (sklearn convention
                                                  # for estimators with max_iter)

def nrmse(y_true, y_pred, *, multioutput="raw_values") -> ndarray | float
```

Phase 2 notes: with several outputs, LMS runs all outputs in one epoch loop (each output keeps its
own weights and updates), so `weight_history_` and the stopping test use J summed over outputs.
Fixed-step LMS diverges if `learning_rate ≥ 2 / max‖h(x)‖²`; `fit` then raises `FloatingPointError`
with the bound for the data. The default `learning_rate="auto"` (owner decision 2026-12-21; the
paper gives no α) uses 1 / max‖[h(x), 1]‖² on the weight-fitting data, half the stability bound;
the resolved value is stored in `learning_rate_`. With `alpha_ridge > 0`, `"auto"` adds
`alpha_ridge / n` to the squared norm, so the penalised update stays stable.

**Extensions added 2026-12-22 at the owner's request** (motivated by notebook 05): `alpha_ridge`
now applies to every solver and to `partial_fit_weights`, `ridge_target="uniform"` pulls the
weights towards 1/T, and `learning_rate_decay` shrinks the LMS step per epoch
(`partial_fit_weights` continues the schedule, counting epochs with `n_iter_`). The defaults (0,
"zero", 0) leave the paper's Algorithm 4.1 unchanged. `weight_history_` always records the
unpenalised cost of Eq. 8. Runtime deps: `scikit-learn>=1.6` (public `validate_data`/tags API),
`scipy` (NNLS).

Module layout:
```
src/wrforest/
  __init__.py        # exports, __version__
  estimator.py       # WeightedRandomForestRegressor
  _solvers.py        # lms (Alg. 4.1, opt. decay/ridge), lstsq (closed-form ridge), nnls (opt. ridge)
  metrics.py         # nrmse
  py.typed
```

## 3. Tests (minimum)
- sklearn `parametrize_with_checks` passes (use `weight_fraction` path).
- With `w = 1/T, C0 = 0` and `max_iter=0`, WRF predictions equal RF predictions exactly.
- LMS converges to the `lstsq` solution (within tolerance) on a well-conditioned synthetic problem.
- Stopping condition: stops at `max_iter` and early when `J ≤ tol` (regression test for the
  pseudo-code bug).
- `multioutput="separate"` gives independent weights per output; `"shared"` uses one forest.
- `nrmse` matches a hand-computed example; handles constant targets (raise, don't divide by zero).
- Reproducibility: same `random_state` → identical `weights_`.
- `fit` with `X_weight=None` uses a contiguous tail split and emits a warning.

## 4. Data format (notebooks only)
Legacy demonstrations are converted once by `notebooks/_support/convert_legacy.py` into tidy files:

    data/processed/{source}_demo{k}.parquet      source ∈ {HH, HR}, k ∈ 1..5
    columns: t [s], Fx Fy Fz [N], Tx Ty Tz [N·m], x y z [m], vx vy vz [m/s], demo_id, source

Units, frames (robot base vs VICON, paper Fig. 7) and the sample rate must be confirmed from legacy
code and written in `data/README.md`. *Done in Phase 3:* N, N·m (torque scale assumed), m, m/s; wrench in the
F/T sensor frame, pose in the VICON `/world` frame; HH ≈ 199.8 Hz, HR 100.0 Hz. Velocity is a
central difference over the mean sample interval (chosen for this repo; see `data/README.md`). If velocity has to be recomputed from positions, document the
differentiation/filtering used and check that it reproduces the legacy velocity columns.

A small sample (`data/sample/`, < 2 MB, subsampled) is committed so notebooks run in CI.
Full data distribution is decided with the owner (see §7).

## 5. Notebooks
All in `notebooks/`, numbered, each opens with a short "what this shows" cell and the paper section.

| Notebook | Content |
|---|---|
| `00_quickstart.ipynb` | WRF on a synthetic nonlinear regression problem; RF vs WRF; weight distribution; LMS convergence (`weight_history_`); comparison of solvers. No robotics. |
| `01_hrc_data.ipynb` | Use case: load the HH and HR demos; summary statistics (samples, max force, max speed) with their definitions stated; force/velocity time series; the D1–D5 split. Cites the paper as the data source. It does not try to reproduce Tables 2–3 (owner decision 2026-12-21; the legacy definitions are documented in `docs/legacy_inventory.md` §11.2). |
| `02_rf_vs_wrf_offline.ipynb` | Use case: RF vs WRF per axis (x/y/z) on HH and HR with the D1–D5 protocol; predicted vs. measured velocity on D5; NRMSE (Eq. 9–10); state the hyperparameters used. It does not compare against the paper's figures (owner decision 2026-12-21). |
| `03_closed_loop_control.ipynb` | Simulated closed loop of paper Fig. 3 (see §6). |
| `05_transfer_by_reweighting.ipynb` | Added 2026-12-21 at the owner's request: re-weighting source trees on a short batch from a changed plant vs RF/MLP alternatives, offline and in closed loop (see §6b). |
| `04_quadruple_tank_benchmark.ipynb` | Added 2026-12-21 at the owner's request: tree ensembles in a closed loop on a standard process-control benchmark, compared with other controllers, with animations (see §6a). |
| `06_regularised_reweighting.ipynb` | Added 2026-12-22 at the owner's request: the decaying LMS step and ridge-to-1/T extensions on notebook 05's transfer test and notebook 04's online scenario (see §6c). |

## 6a. Benchmark notebook (04)
- **Plant:** quadruple-tank process, K.H. Johansson, IEEE TCST 8(3) (2000), Eq. 1, minimum-phase
  point P−.
  - Tables I–II values and the P− PI tuning are taken as quoted in Saeed, Uddin & Katebi (WASET
    2010, Table II), cross-checked with arXiv:1901.03315.
  - Steady state from Eq. 1 at the published voltages is within 0.2 cm of the published levels
    (the published values are rounded).
- **Contenders:**
  - decentralised PI (Johansson tuning);
  - NMPC with the exact model, offset-free by DMC output-bias correction;
  - learned inverse-model feedforward + the same PI, for RF, WRF, MLP and GP. All four are trained
    on the same open-loop identification data, split trees / weights / validation as in paper §5.2.
- **Scenarios:** set-point tracking, then a 30 % loss of pump 1's gain at 360 s. In the fault run a
  WRF also re-weights its trees online with `partial_fit_weights` (extension).
- **Chosen for this repo:** every other number, as listed in `notebooks/_support/quadtank.py` →
  `Setup`, `Plant` limits and the controller defaults.
- **Result:** reported as it came out. The trees work in the loop but do not beat PI; MLP and GP
  do slightly better; online weighting learned the gain loss but made tracking worse. The notebook
  states this.

## 6b. Transfer notebook (05)
- **Source and targets:** the same plant and inverse model as notebook 04. Trees are grown on the
  nominal plant. There are two changed target plants: pump 1 at 70 % gain, and γ1 = 0.60.
- **Comparison:** given 5, 15 or 30 minutes of target data (3 batches each), the notebook compares
  - WRF re-weighting (LMS; `nnls`/`lstsq` as extensions),
  - RF on source only, on the target only, and on pooled data,
  - MLP on source only, and fine-tuned (50 `partial_fit` passes; the source MLP is trained for
    500 epochs without early stopping, which `partial_fit` requires).
- **Closed loop:** every model gives the feedforward, with the PI of notebook 04.
- **Post hoc:** the `nnls` closed-loop run was added after the first run, and is labelled so in
  the notebook.
- **Result, as it came out:**
  - Offline, re-weighting beats every RF alternative for the pump fault by 5–10 %, but not for the
    valve change.
  - In closed loop the LMS-re-weighted WRF chatters, because its large mixed-sign weights amplify
    sensor noise; `nnls` avoids this.
  - This motivated the two extensions tested in notebook 06 (§6c).

## 6c. Regularised re-weighting notebook (06)
- **Set-up:** notebook 05's source trees, targets, batches and validation runs, unchanged.
- **Fixed before the run (chosen):** `learning_rate_decay=1`; λ = f·s with
  f ∈ {1e-3, 1e-2, 1e-1, 1}, chosen by blocked 3-fold CV (mean squared error) on the target batch
  only, where s is the mean over trees of Σᵢ hⱼ(xᵢ)².
- **Compared:** paper LMS, LMS + decay, LMS + decay + ridge to 1/T, closed-form ridge to 1/T, and
  RF on source / target / pooled data. Then closed loop on both targets, and notebook 04's fault
  scenario with online weighting, with and without the ridge.
- **Post hoc:** the online ridge with f = 0.1 and f = 1 was added after the CV-chosen λ changed
  nothing; it is labelled so.
- **Result, as it came out:**
  - The decay does the work. It beats every RF alternative by 13–22 % (pump) and about 11 %
    (valve, 15–30 min), keeps the weights moderate and the noise sensitivity close to a new
    forest's.
  - The CV-chosen ridge adds almost nothing on top; the closed-form ridge with the same λ is less
    reliable.
  - In closed loop: pump fault 440 (paper LMS 502, RF 427, PI 394); valve change 393, the best.
  - Online weighting is not fixed by the ridge (IAE 542–549 against 545).

## 6. Closed-loop control notebook (03)

Reproduce the **structure** of paper Fig. 3 in simulation, at the legacy control rate if known
(else 100 Hz, stated as chosen):

```
human force model ──► + gravity/payload + sensor bias ──► IFC (subtract model) ──► f_H
f_H ──► WRF (per-axis) ──► v_ref ──►(+)──► PI ──► u ──► robot velocity plant ──► v, x
                                      ▲(−)                                         │
                                      └──────────────── measured v ◄───────────────┘
```

- **Robot plant:** Cartesian velocity-controlled arm, first-order lag per axis
  `τ v̇ = u − v`, saturated at 0.06 m/s (the HR safety limit, paper §6.1).
- **PI on velocity error** `e = v_ref − v_meas` (Fig. 3). Gain scheduling as in paper §5.3 /
  Table 1: gross gains far from the target, fine gains within 20 mm in the XY plane. Table 1's
  values (P = 41.0 / I = 0.5 gross, P = 2.5 / I = 0 fine) were tuned for the real robot; in
  simulation start from them, re-tune if unstable, and say so.
- **Internal Force Compensation (IFC):** simulated as known payload gravity + constant sensor bias,
  removed by subtraction. Mention that the real system used a learned compensation model (paper ref
  [33]); do not reimplement it unless found in legacy code.
- **Human model (stand-in, clearly labelled):** virtual operator pulling the load towards a goal,
  `F = K_h (x_goal − x) − D_h ẋ`, saturated, with noise; torques from a fixed lever arm
  `T = r × F`. This is illustrative only.
- **Scenarios:** (a) co-manipulation: start → goal (Fig. 10); (b) co-assembly: start → goal with
  gain switching near the target.
- **Outputs:** trajectories, interaction force over time, time-to-goal, mean interaction force for
  RF vs WRF (Figs. 15–16 style). State plainly that simulated numbers are not comparable with the
  paper's experimental ones.
- **Phase 4 deviations (2026-12-21):**
  - The human stand-in gets an integral term, `+ K_i ∫(x_goal − x) dt`, with anti-windup at the
    force limit. In trials, the pure spring-damper never compensated the learned map's errors, and
    no run reached the goal.
  - The world → sensor rotation and the lever arm `r` are estimated from the training demo
    (Kabsch alignment of force with velocity; least-squares `r`). The recordings do not contain the
    transform, and the model expects a sensor-frame wrench.
  - Notebook 03 uses `n_estimators = 20` for speed.
  - The sim code lives in `notebooks/_support/closed_loop.py`.
- **Robot:** the paper's experiments used only the Motoman SDA10D. Describe the simulated plant as a
  generic velocity-controlled arm with the SDA10D's HR speed limit; never refer to a UR10.
- **Optional (only if Motoman deployment code is found):** a markdown cell describing how the
  trained model was deployed on the SDA10D (ROS-Industrial node, topics, rate, message types), with
  excerpts quoted from the legacy scripts and their path. No ROS import in the notebook. Code from
  `ur10_comanipulation(2)` is not used here.

## 7. Release and data rights
- `CITATION.cff` citing the paper DOI; README "How to cite".
- Licence: **MIT** (owner's choice, 2026-12-21; set when the GitHub repo was created).
- **Data:** collected at Loughborough University under EPSRC DigiTOP (EP/R032718/1) with human
  participants. Before committing or publishing any real data, the owner confirms (a) whether it is
  already in the Loughborough data repository (then link it, don't duplicate), and (b) that the
  university/project allows release. Until then only the code and synthetic data are public.
  **2026-12-21: the owner approved publishing the co-manipulation demos as a use-case dataset.**
  Phase 3: full processed data (9.5 MB) and the sample are committed to git; data licence
  **CC BY 4.0** (`data/LICENSE.md`), code MIT.
- Zenodo archive of the GitHub release for a citable software DOI (owner's go-ahead).
