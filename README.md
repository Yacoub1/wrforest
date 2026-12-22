# wrforest

**Weighted Random Forest (WRF) regression** for Python, compatible with scikit-learn.

A random forest averages its trees with equal weights. A WRF learns one weight per tree, plus a
constant term, from data the trees were not trained on:

$$P^*(x) = \sum_{j=1}^{T} w_j\, h_j(x) + C_0$$

The weights minimise the squared error on that held-out data. By default they are fitted with the
least-mean-squares (LMS) rule from the paper, so trees that generalise well count more. The method
fits any tabular regression problem. Human–robot co-manipulation is one worked use case in
[`notebooks/`](notebooks/).

> **Status: alpha (0.1.0, not yet released).** The API follows [`docs/SPEC.md`](docs/SPEC.md) and
> may still change.

## Install

Not on PyPI yet. From a clone, with Python ≥ 3.10 and [Poetry](https://python-poetry.org/) ≥ 2.0:

```bash
poetry install                           # library only
poetry install --with dev,notebooks      # plus tests, linters and notebook dependencies
```

Runtime dependencies: `numpy`, `scikit-learn ≥ 1.6`, `scipy`.

## Usage

```python
from sklearn.datasets import make_friedman1
from wrforest import WeightedRandomForestRegressor, nrmse

X, y = make_friedman1(n_samples=3000, noise=1.0, random_state=0)
X_tree, y_tree = X[:1000], y[:1000]  # grows the trees
X_w, y_w = X[1000:2000], y[1000:2000]  # fits the tree weights (separate data)
X_test, y_test = X[2000:], y[2000:]

model = WeightedRandomForestRegressor(n_estimators=50, random_state=0)
model.fit(X_tree, y_tree, X_weight=X_w, y_weight=y_w)
print(model.weights_.shape, model.intercept_)  # (1, 50) tree weights, C0
print(nrmse(y_test, model.predict(X_test)))  # NRMSE (paper Eq. 9-10)
```

Main options (full list in [`docs/SPEC.md`](docs/SPEC.md) §2 and the docstrings):

| Parameter / method | Default | What it does |
|---|---|---|
| `weight_solver` | `"lms"` | `"lms"` is the paper's Algorithm 4.1. `"lstsq"` (closed form) and `"nnls"` (non-negative weights) are extensions. |
| `learning_rate` | `"auto"` | LMS step size α. `"auto"` uses 1 / max‖[h(x), 1]‖², half the stability bound. |
| `learning_rate_decay` | `0.0` | Extension: step α / (1 + d·(k − 1)) in epoch k. `0` is the paper's constant step. Recommended (e.g. `1`) when re-weighting on a small or shifted dataset; see notebook 06. |
| `alpha_ridge`, `ridge_target` | `0.0`, `"zero"` | Extension: adds ½λ‖w − w_ref‖² to Eq. 8, for every solver. `ridge_target="uniform"` pulls the weights towards 1/T, the plain forest. |
| `max_iter`, `tol` | `100`, `0.0` | Epoch limit K_max and cost threshold C_th. |
| `multioutput` | `"separate"` | One forest per output, as in the paper. `"shared"` (one multi-output forest) is an extension. |
| `forest_params` | `None` | Passed to `sklearn.ensemble.RandomForestRegressor`. |
| `fit(X, y, X_weight=, y_weight=)` | | Without `X_weight`, the last `weight_fraction` of rows fits the weights, with a warning. |
| `from_forest(forest)` | | Wraps an already fitted `RandomForestRegressor`. Extension. |
| `partial_fit_weights(X, y)` | | One LMS pass per call, for online weighting. Extension. |
| `predict_trees(X)` | | Per-tree predictions H(X), shape `(n_samples, n_outputs, n_estimators)`. |

## Notebooks

| Notebook | Content |
|---|---|
| [`00_quickstart`](notebooks/00_quickstart.ipynb) | WRF on a synthetic problem: weights, convergence, solvers, online updates. |
| [`01_hrc_data`](notebooks/01_hrc_data.ipynb) | The co-manipulation data: wrench in, velocity out. |
| [`02_rf_vs_wrf_offline`](notebooks/02_rf_vs_wrf_offline.ipynb) | RF vs WRF on held-out demonstrations. |
| [`03_closed_loop_control`](notebooks/03_closed_loop_control.ipynb) | RF and WRF as the human-intent model in a simulated velocity controller. |
| [`04_quadruple_tank_benchmark`](notebooks/04_quadruple_tank_benchmark.ipynb) | Closed-loop benchmark on the quadruple-tank process: tree ensembles vs PI, NMPC, MLP and GP, with a pump fault and animations. |
| [`05_transfer_by_reweighting`](notebooks/05_transfer_by_reweighting.ipynb) | Transfer: re-weighting trees grown on one plant with a short batch from a changed plant, offline and in closed loop. |
| [`06_regularised_reweighting`](notebooks/06_regularised_reweighting.ipynb) | The decaying LMS step and the ridge towards 1/T (extensions) on notebook 05's transfer test and notebook 04's online-weighting scenario. |

They run top to bottom on the bundled sample data in about five minutes or less each. Robotics code lives only
in the notebooks; the `wrforest` package has no robotics dependencies.

## Results so far

These numbers come from the notebooks as committed, run on the bundled sample data with seed 0. A
lower NRMSE is better.

| Where | RF | WRF (LMS, paper) | WRF lstsq (ext.) | WRF nnls (ext.) |
|---|---|---|---|---|
| `00` synthetic (Friedman #1), test | 0.0697 | 0.0686 | 0.0681 | 0.0673 |
| `02` human–human, test demo, mean of 3 axes | **0.179** | 0.266 | 0.249 | 0.286 |
| `02` human–robot, test demo, mean of 3 axes | 0.113 | 0.122 | 0.159 | **0.096** |

On the synthetic problem, every weighting method slightly improves on the RF. On the
co-manipulation data, the paper's LMS weighting was **worse** than the plain RF on the held-out
demonstration, for both sources. The paper reports the opposite. The gap has not been closed and
is shown as it is.

In the simulated closed loop (`03`), the RF model reaches the goal in about 25.6 s. The WRF model
never reaches it; the stand-in human's force saturates at its 150 N limit. That is a simulation
with a stand-in human, so it says nothing about the paper's robot experiments.

On the quadruple-tank benchmark (`04`), the learned model gives the feedforward and Johansson's
PI closes the loop:

| Controller | IAE nominal [cm s] | IAE with pump fault [cm s] |
|---|---|---|
| PI (Johansson), alone | 308 | 319 |
| NMPC (exact model) | 406 | 803 |
| RF + PI | 327 | 349 |
| WRF + PI | 326 | 351 |
| MLP + PI | **281** | **318** |
| GP + PI | **281** | 320 |
| WRF + PI, online weights (ext.) | — | 545 |

The trees work in the loop but do not beat PI on this smooth plant, while MLP and GP do slightly
better. Online weighting learned the pump's gain loss, but its noisy updates made tracking worse.

Notebook `05` tests what weighting is for: adapting trees grown on one plant with a short batch
from a changed plant.
- **Pump fault, offline:** re-weighting beat every RF alternative by 5–10 %, namely the source-only
  RF, a new forest on the target data, and a pooled forest.
- **Valve change, offline:** it did not help.
- **Closed loop:** the paper's LMS gave large, mixed-sign weights that amplify sensor noise. The
  non-negative solver (extension) avoids this.
- **MLP:** fine-tuning was the most accurate transfer method offline.

Notebook `06` repeats that test with two opt-in extensions:
- **Decaying LMS step** (`learning_rate_decay=1`): re-weighting then beat every RF alternative by
  13–22 % on the pump fault and by about 11 % on the valve change (with 15–30 min of data; a tie
  with 5 min). Noise sensitivity fell to about that of a newly grown forest.
- **Closed loop:** IAE on the pump fault fell from 502 to 440, level with the RF but still behind
  PI alone (394). On the valve change it was the best controller (393, against PI 428 and RF 408).
- **Ridge towards 1/T,** with λ chosen by cross-validation on the target batch: almost no change
  on top of the decay. It did not fix online weighting either (IAE 542–549, against 545).

## Relation to the paper

The method comes from:

> A. Al-Yacoub, Y.C. Zhao, W. Eaton, Y.M. Goh, N. Lohse. *Improving human robot collaboration
> through Force/Torque based learning for object manipulation.* Robotics and Computer-Integrated
> Manufacturing 69 (2021) 102111. https://doi.org/10.1016/j.rcim.2020.102111

This repository implements the WRF method as a general-purpose library. It does not aim to
reproduce the paper's figures. Defaults follow the paper; everything else is opt-in and marked as
an extension in the docstrings.

**Known deviations from the paper:**

- **Loop condition.** Algorithm 4.1 reads `while k ≤ K_max OR J(W) ≤ C_th`. The code uses the
  intended `k ≤ K_max AND J(W) > C_th`.
- **Not stated in the paper, chosen for this repo:**
  - initial weights `w_j = 1/T` and `C_0 = 0`, so the starting WRF equals the RF;
  - the `"auto"` step size;
  - when there are several outputs, one shared epoch loop with the cost summed over outputs.
- **Extensions.** The `lstsq`/`nnls` solvers, `multioutput="shared"`, `from_forest` and
  `partial_fit_weights` (online weighting, which the paper lists as future work).
- **Co-manipulation notebooks.**
  - The closed loop in `03` is a simulation with a stand-in human model, not the robot experiment.
  - The sensor frame and lever arm are estimated from the data, because the recordings do not
    contain them.
  - Details are in [`docs/SPEC.md`](docs/SPEC.md) §6.

Where the data, hyperparameters and units came from is recorded in
[`docs/legacy_inventory.md`](docs/legacy_inventory.md) and [`data/README.md`](data/README.md).

## How to cite

If you use this software, please cite the paper above. [`CITATION.cff`](CITATION.cff) has the
details; GitHub shows them under "Cite this repository".

```bibtex
@article{alyacoub2021wrf,
  author  = {Al-Yacoub, A. and Zhao, Y.C. and Eaton, W. and Goh, Y.M. and Lohse, N.},
  title   = {Improving human robot collaboration through Force/Torque based learning for object manipulation},
  journal = {Robotics and Computer-Integrated Manufacturing},
  volume  = {69},
  pages   = {102111},
  year    = {2021},
  doi     = {10.1016/j.rcim.2020.102111}
}
```

## Development

```bash
poetry run pytest                                   # unit tests
poetry run pytest --nbmake notebooks/               # execute the notebooks
poetry run ruff check . && poetry run ruff format --check .
poetry run mypy src
```

Changes are listed in [`CHANGELOG.md`](CHANGELOG.md).

## Licence

Code: MIT, see [`LICENSE`](LICENSE). Data in `data/`: CC BY 4.0, see
[`data/LICENSE.md`](data/LICENSE.md).
