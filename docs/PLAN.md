# PLAN — build order

Work in phases. Finish each acceptance list before moving on. ⏸ = stop and get the owner's OK.

## Phase 0 — Legacy triage ✅ (2026-12-21)
Follow `docs/LEGACY_TRIAGE.md`.
- [x] `docs/legacy_inventory.md` exists and covers every legacy file.
- [x] All 10 demonstrations identified (`legacy_inventory.md` §11.1).
- [x] The legacy WRF implementation found and quoted; hyperparameters recovered or listed as missing.
- [x] H1–H5 resolved; UR10 package summarised and marked out of scope.
- [x] Owner confirms the mapping (2026-12-21).

## Phase 1 — Scaffold ✅ (2026-12-21, CI not yet run remotely)
- [x] `poetry new --src` equivalent; PEP 621 `pyproject.toml`; Python ≥ 3.10.
- [x] Groups: `dev` (pytest, pytest-cov, ruff, mypy, nbmake, nbstripout, pre-commit),
      `notebooks` (jupyterlab, pandas, pyarrow, matplotlib).
- [x] Ruff, mypy, pytest config in `pyproject.toml`; pre-commit with ruff + nbstripout.
- [~] GitHub Actions: lint, type-check, tests on 3.10–3.13, nbmake on `notebooks/` with sample data.
      Workflow written (`.github/workflows/ci.yml`); not yet run, because there is no remote yet. Only Python 3.12 was tested locally.
- [x] `README.md` stub, `CITATION.cff`, `LICENSE` placeholder. Licence: MIT (owner's choice). Repo: github.com/Yacoub1/wrforest (private).

## Phase 2 — Core library ✅ (2026-12-21)
- [x] `metrics.nrmse` + tests.
- [x] `_solvers.lms` implementing Algorithm 4.1 (fixed loop condition), plus `lstsq`, `nnls`.
- [x] `WeightedRandomForestRegressor` per SPEC §2, including `from_forest`, `fit_weights`,
      `partial_fit_weights`, `predict_trees` (plus `n_iter_`, see SPEC §2 notes).
- [x] All SPEC §3 tests pass; coverage ≥ 90 % on `src/` (99 %).
- [x] Docstrings cite paper equations; extensions labelled.

## Phase 3 — Data ✅ (2026-12-21)
- [x] `notebooks/_support/convert_legacy.py` reads from `$WRF_LEGACY_DIR`, writes
      `data/processed/` per SPEC §4. Idempotent (byte-identical re-runs); refuses to write outside
      the repo; checks row counts against §11.1 of the inventory.
- [x] `data/README.md`: provenance, units, frames, sample rate, conversion choices.
- [x] `data/sample/` created (1.8 MB: all 10 demos at ≈ 50 Hz, float32) + `tests/test_sample_data.py`.
- [x] Full data (`data/processed/`, 9.5 MB, largest file 1.8 MB) committed as plain git files
      (owner decision 2026-12-21; no LFS needed).
- [x] Data licence: CC BY 4.0, `data/LICENSE.md` (owner decision 2026-12-21; code stays MIT).

## Phase 4 — Notebooks ✅ (2026-12-21)
- [x] `00_quickstart` (synthetic only).
- [x] `01_hrc_data`: co-manipulation use case (data, statistics with stated definitions, D1–D5 split). No paper reproduction.
- [x] `02_rf_vs_wrf_offline`: RF vs WRF on the use case with the D1–D5 protocol and NRMSE. No side-by-side with the paper.
- [x] `03_closed_loop_control` per SPEC §6 (deviations recorded there).
- [x] All run top-to-bottom via `pytest --nbmake` on sample data (≈ 4 min in total locally;
      CI timeout raised to 900 s per notebook).

## Phase 4b — Benchmark notebook ✅ (2026-12-21, owner request)
- [x] `04_quadruple_tank_benchmark.ipynb`: quadruple-tank benchmark (Johansson 2000); PI, NMPC,
      RF/WRF/MLP/GP + PI; pump-fault scenario with online weighting; two animations. Runs in
      about 5 min; see SPEC §6a.

## Phase 4c — Transfer notebook ✅ (2026-12-21, owner request)
- [x] `05_transfer_by_reweighting.ipynb`: re-weighting source trees on a changed plant vs RF/MLP
      alternatives; offline over 5/15/30 min of target data, then closed loop; one animation.
      About 4.5 min; see SPEC §6b.
- [x] Owner decided (2026-12-22): add both as opt-in extensions; see Phase 4d.

## Phase 4d — Regularised re-weighting ✅ (2026-12-22, owner request)
- [x] `learning_rate_decay` (LMS step α/(1 + d(k−1))) and `ridge_target` (`"zero"` / `"uniform"`);
      `alpha_ridge` now works with every solver and with `partial_fit_weights`. Defaults unchanged.
      Tests in `tests/test_solvers.py` and `tests/test_estimator.py`.
- [x] `06_regularised_reweighting.ipynb`: both extensions on notebook 05's transfer test and
      notebook 04's online scenario. About 3.7 min with 8 cores (the 18 batches run in parallel
      with joblib); see SPEC §6c.

## Phase 5 — Docs and release prep ✅ (2026-12-21, except the owner decisions)
- [x] README: what WRF is (3–4 sentences), install, 10-line usage example, notebook index,
      how to cite, relation to the paper, known deviations from the paper.
- [x] `docs/legacy_inventory.md` kept as provenance record (or moved to `docs/provenance.md`).
      Kept in place; the local drive path in §11 was replaced by `$DRIVE`.
- [x] Version 0.1.0, CHANGELOG. `poetry build` gives a 16 KB wheel/sdist with only `src/`,
      README, LICENSE and pyproject; the README example runs from the installed wheel.
- [ ] ⏸ Owner decides: GitHub public, PyPI name, Zenodo DOI, data release route.
