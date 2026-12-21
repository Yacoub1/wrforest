# Notebooks

Each notebook shows one use of `wrforest`. They run top to bottom on the bundled sample data
(`data/sample/`) in a few minutes; set `KIND = "processed"` in 01–03 for the full-rate data.

| Notebook | Content |
|---|---|
| `00_quickstart.ipynb` | WRF on a synthetic nonlinear regression problem (no robotics). |
| `01_hrc_data.ipynb` | Use case: human–robot co-manipulation data. |
| `02_rf_vs_wrf_offline.ipynb` | Use case: RF vs WRF on the co-manipulation data. |
| `03_closed_loop_control.ipynb` | Use case: simulated closed-loop control. |

`_support/` holds helper code for these notebooks only. The `wrforest` package never imports it.
Install the notebook dependencies with `poetry install --with dev,notebooks`.
