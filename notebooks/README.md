# Notebooks

Each notebook shows one use of `wrforest`. They run top to bottom on the bundled sample data
(`data/sample/`) in a few minutes; set `KIND = "processed"` in 01–03 for the full-rate data.

| Notebook | Content |
|---|---|
| `00_quickstart.ipynb` | WRF on a synthetic nonlinear regression problem (no robotics). |
| `01_hrc_data.ipynb` | Use case: human–robot co-manipulation data. |
| `02_rf_vs_wrf_offline.ipynb` | Use case: RF vs WRF on the co-manipulation data. |
| `03_closed_loop_control.ipynb` | Use case: simulated closed-loop control. |
| `04_quadruple_tank_benchmark.ipynb` | Benchmark: tree ensembles in a closed loop on the quadruple-tank process vs PI, NMPC, MLP and GP, with animations. |
| `05_transfer_by_reweighting.ipynb` | Transfer: re-weight trees grown on one plant using a short batch from a changed plant, vs RF and MLP alternatives. |
| `06_regularised_reweighting.ipynb` | The decaying LMS step and the ridge towards 1/T (extensions) on the transfer test of 05 and the online scenario of 04. |

`_support/` holds helper code for these notebooks only. The `wrforest` package never imports it.
Install the notebook dependencies with `poetry install --with dev,notebooks`.
