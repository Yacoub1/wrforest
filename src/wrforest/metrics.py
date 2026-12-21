"""Evaluation metrics used in the paper.

Reference: Al-Yacoub et al., RCIM 69 (2021) 102111, Eq. 9-10.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["nrmse"]


def nrmse(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    multioutput: Literal["raw_values", "uniform_average"] = "raw_values",
) -> NDArray[np.float64] | float:
    """Normalised root-mean-square error (paper Eq. 9-10).

    ``NRMSE = sqrt(mean((y_true - y_pred)**2)) / (max(y_true) - min(y_true))``, computed per output
    column. The normalising range is taken from ``y_true`` (the test target), as in the paper's
    evaluation code.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
        Measured target values.
    y_pred : array-like of the same shape as ``y_true``
        Predicted values.
    multioutput : {"raw_values", "uniform_average"}, default="raw_values"
        ``"raw_values"`` returns one NRMSE per output, as an array of shape ``(n_outputs,)``
        (shape ``(1,)`` for a 1-D target). ``"uniform_average"`` returns their mean as a float.

    Returns
    -------
    ndarray of shape (n_outputs,) or float
        The NRMSE per output, or its average.

    Raises
    ------
    ValueError
        If the shapes differ, the input is empty or not finite, or an output column of ``y_true``
        is constant (its range is zero, so the NRMSE is undefined).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred have different shapes: {yt.shape} vs {yp.shape}.")
    if yt.ndim == 1:
        yt, yp = yt[:, np.newaxis], yp[:, np.newaxis]
    if yt.ndim != 2 or yt.shape[0] == 0:
        raise ValueError(f"Expected a non-empty 1-D or 2-D target; got shape {yt.shape}.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("y_true and y_pred must be finite.")

    value_range = yt.max(axis=0) - yt.min(axis=0)
    if np.any(value_range == 0):
        constant = np.flatnonzero(value_range == 0).tolist()
        raise ValueError(f"y_true is constant in output column(s) {constant}; NRMSE is undefined.")

    rmse = np.sqrt(np.mean((yt - yp) ** 2, axis=0))
    scores: NDArray[np.float64] = rmse / value_range
    if multioutput == "raw_values":
        return scores
    if multioutput == "uniform_average":
        return float(np.mean(scores))
    raise ValueError(f"multioutput must be 'raw_values' or 'uniform_average'; got {multioutput!r}.")
