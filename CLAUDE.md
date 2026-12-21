# CLAUDE.md — wrforest

Reference implementation of **Weighted Random Forest (WRF) regression** from:

> A. Al-Yacoub, Y.C. Zhao, W. Eaton, Y.M. Goh, N. Lohse. *Improving human robot collaboration
> through Force/Torque based learning for object manipulation.* Robotics and Computer-Integrated
> Manufacturing 69 (2021) 102111. https://doi.org/10.1016/j.rcim.2020.102111

The repository is published alongside the paper. The **library** is a general-purpose,
scikit-learn-compatible regressor. The **robotics** material (HRC co-manipulation data, force/torque
→ velocity mapping, closed-loop control) lives **only in notebooks** as illustration.

`wrforest` is a working name; check PyPI availability before the first release and ask the owner.

All experiments in the paper used a **Motoman SDA10D** dual-arm robot. The legacy folder
`ur10_comanipulation(2)` is a separate UR10 effort and is out of scope.

## Read first
- `docs/SPEC.md` — the method, equations → code mapping, public API, notebook contents.
- `docs/LEGACY_TRIAGE.md` — how to identify the old PhD files. **Do this before writing code.**
- `docs/PLAN.md` — phases, order, acceptance criteria.

## Hard rules
1. **Python + Poetry only.** Poetry ≥ 2.0, PEP 621 `[project]` table in `pyproject.toml`, `src/` layout.
   No `setup.py`, no `requirements.txt`, no conda env files.
2. **Core package has no robotics dependencies.** Runtime deps: `numpy`, `scikit-learn` (and `scipy`
   only if a solver needs it). No ROS, no rospy, no pandas, no matplotlib in `src/`.
3. **Robotics lives in `notebooks/`** (plus small helpers in `notebooks/_support/`, not importable from
   the package). Notebook-only deps go in a Poetry dependency group `notebooks`.
4. **Legacy files are read-only.** They live outside the repo at `$WRF_LEGACY_DIR`
   (default `~/Documents/WRF_regression/old_files`). Never modify, move or delete them. Never copy
   them wholesale into the repo; port deliberately, file by file, and record provenance.
5. **Paper fidelity vs. extensions.** The default behaviour must follow the paper (Algorithm 4.1,
   Eq. 7–8). Anything not in the paper (other solvers, constraints, online weighting) is an
   *extension*: opt-in, labelled as such in docstrings and docs.
6. **No invented numbers.** Hyperparameters, sample rates, units and gains not stated in the paper
   must come from the legacy code/notebooks (cite file + line in `docs/legacy_inventory.md`) or be
   marked "chosen for this repo, not from the paper". Never tune results to match paper figures;
   report the gap honestly.
7. **Do not load legacy pickles into the project environment.** If inspecting old model files is
   necessary, do it in a throwaway venv pinned to the old scikit-learn version, read metadata only,
   and never ship them.
8. **Ask the owner before:** publishing anything (PyPI, GitHub public, Zenodo), choosing a licence,
   adding any dataset to the repo (data rights — see SPEC §7), or deviating from SPEC's public API.

## Commands
```bash
poetry install --with dev,notebooks      # full dev environment
poetry run pytest                        # unit tests
poetry run pytest --nbmake notebooks/    # execute notebooks (CI uses the small sample data)
poetry run ruff check . && poetry run ruff format --check .
poetry run mypy src
```

## Conventions
- Python ≥ 3.10. Type hints everywhere in `src/`; `mypy --strict` clean.
- NumPy-style docstrings; every public function references the paper equation it implements.
- Ruff for lint + format (line length 100).
- Random seeds explicit (`random_state`) in tests and notebooks; results must be reproducible.
- Tests: `tests/` mirrors `src/wrforest/`. Use sklearn's `parametrize_with_checks` for the estimator.
- Notebooks: outputs stripped before commit (`nbstripout`), run top-to-bottom in < 5 min on a laptop
  with the bundled sample data. A notebook is never the only place a result is computed if the
  library should own that logic.
- Commits: small, imperative subject line. Don't commit data files > 10 MB; use Git LFS or an
  external archive (decide with the owner).

## Definition of done (per change)
Tests pass, ruff + mypy clean, notebooks execute, docs updated if the API or behaviour changed,
and any new number in a notebook or README is traceable to code or a cited legacy source.
