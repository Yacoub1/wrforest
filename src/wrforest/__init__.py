"""wrforest: Weighted Random Forest (WRF) regression.

Reference implementation of the method in A. Al-Yacoub et al., *Improving human robot
collaboration through Force/Torque based learning for object manipulation*, Robotics and
Computer-Integrated Manufacturing 69 (2021) 102111, https://doi.org/10.1016/j.rcim.2020.102111.
"""

from importlib.metadata import PackageNotFoundError, version

from wrforest.estimator import WeightedRandomForestRegressor
from wrforest.metrics import nrmse

try:
    __version__ = version("wrforest")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0"

__all__ = ["WeightedRandomForestRegressor", "__version__", "nrmse"]
