# wrforest

**Weighted Random Forest (WRF) regression** for Python, compatible with scikit-learn.

A random forest averages its trees with equal weights. WRF learns one weight per tree (plus a
constant term) from data that the trees were not trained on. Trees that generalise well therefore
count more in the prediction. The method is general: it fits any tabular regression problem.
Human–robot co-manipulation is one example use case in `notebooks/`. Nonlinear process control
(e.g. pressure or flow) is a possible future one.

> **Status: pre-alpha, work in progress.** The estimator API is specified in `docs/SPEC.md` and
> arrives in Phase 2 (`docs/PLAN.md`).

## Install (development)

Requires Python ≥ 3.10 and [Poetry](https://python-poetry.org/) ≥ 2.0.

```bash
poetry install --with dev,notebooks
poetry run pytest
```

## Origin of the method

The method was introduced in:

> A. Al-Yacoub, Y.C. Zhao, W. Eaton, Y.M. Goh, N. Lohse. *Improving human robot collaboration
> through Force/Torque based learning for object manipulation.* Robotics and Computer-Integrated
> Manufacturing 69 (2021) 102111. https://doi.org/10.1016/j.rcim.2020.102111

If you use this software, please cite the paper (see `CITATION.cff`).

## Licence

Code: MIT, see `LICENSE`. Data in `data/`: CC BY 4.0, see `data/LICENSE.md`.
