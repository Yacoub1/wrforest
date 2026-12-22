# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

First version. Not yet tagged or published.

### Added
- `WeightedRandomForestRegressor`: a scikit-learn compatible estimator that learns one weight per
  tree plus an intercept (paper Eq. 7–8) on data the trees were not trained on.
  - `weight_solver="lms"` (default) is the paper's Algorithm 4.1, with the loop condition
    corrected to `k ≤ K_max AND J > C_th`.
  - Weights start at `1/T` and the intercept at 0, so the untrained WRF equals the RF.
  - `learning_rate="auto"` (default) uses α = 1 / max‖[h(x), 1]‖², half the LMS stability bound.
    The paper gives no α.
  - Extensions, not in the paper: `weight_solver="lstsq"` (closed form) and
    `"nnls"` (non-negative weights), `multioutput="shared"`, `from_forest` and
    `partial_fit_weights` (online weighting).
  - Extensions, not in the paper: `alpha_ridge` (for every solver) with
    `ridge_target="zero"|"uniform"` (penalty towards 0 or towards the forest's 1/T), and
    `learning_rate_decay` (LMS step α / (1 + d·(k − 1))). The defaults keep Algorithm 4.1.
- `nrmse`: RMSE normalised by the range of the target (paper Eq. 9–10).
- Co-manipulation use-case data in `data/` (CC BY 4.0): five human–human and five human–robot
  demonstrations, processed in full and as a small sample.
- Notebooks `00`–`03`: quickstart, data tour, offline RF vs WRF comparison, and a simulated
  closed-loop controller.
- Notebook `04`: closed-loop benchmark on the quadruple-tank process (Johansson 2000). It compares
  RF/WRF feedforward with PI, NMPC, MLP and GP, includes a pump-fault scenario with online
  weighting, and has animations.
- Notebook `05`: transfer by re-weighting. Source trees are adapted to a changed plant with a short
  target batch, and compared with RF and MLP alternatives, offline and in closed loop.
- Notebook `06`: the decaying LMS step and the ridge towards 1/T on notebook 05's transfer test and
  notebook 04's online-weighting scenario.
