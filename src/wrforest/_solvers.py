"""Solvers for the tree weights of a Weighted Random Forest.

All solvers work on the tree-prediction tensor ``H`` of shape ``(n_samples, n_outputs, n_trees)``
(``H[i, o, j]`` = prediction of tree ``j`` for output ``o`` on sample ``i``) and the target ``Y`` of
shape ``(n_samples, n_outputs)``. Each output has its own weight vector and intercept: output ``o``
is predicted as ``H[:, o, :] @ W[o] + c[o]`` (paper Eq. 7).

Each solver returns ``(W, c, history)``, where ``history`` holds the cost J(W) of paper Eq. 8,
``J = 0.5 * sum of squared residuals`` summed over outputs, first at the starting weights and then
after every epoch (closed-form solvers count as one epoch).

Reference: Al-Yacoub et al., RCIM 69 (2021) 102111, §4.2, Eq. 7-8, Algorithm 4.1.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls as _scipy_nnls

FloatArray = NDArray[np.float64]

__all__ = ["cost", "lms", "lstsq", "nnls"]


def cost(H: FloatArray, Y: FloatArray, W: FloatArray, c: FloatArray) -> float:
    """Cost J(W) of paper Eq. 8: half the sum of squared residuals, summed over outputs.

    Parameters
    ----------
    H : ndarray of shape (n_samples, n_outputs, n_trees)
        Tree predictions.
    Y : ndarray of shape (n_samples, n_outputs)
        Targets.
    W : ndarray of shape (n_outputs, n_trees)
        Tree weights.
    c : ndarray of shape (n_outputs,)
        Intercepts (C0 in Eq. 7).

    Returns
    -------
    float
        ``0.5 * sum((Y - (H W + c))**2)``.
    """
    residual = Y - (np.einsum("not,ot->no", H, W) + c)
    return 0.5 * float(np.sum(residual**2))


def lms(
    H: FloatArray,
    Y: FloatArray,
    W: FloatArray,
    c: FloatArray,
    *,
    learning_rate: float,
    max_iter: int,
    tol: float,
    fit_intercept: bool,
    shuffle: bool,
    rng: np.random.RandomState,
) -> tuple[FloatArray, FloatArray, list[float]]:
    """Fit tree weights by least-mean-squares / stochastic gradient descent (paper Algorithm 4.1).

    For each epoch, while ``k <= max_iter`` **and** ``J(W) > tol``, every sample ``i`` (in shuffled
    order if ``shuffle``) updates, independently for each output::

        e_i = y_i - (w . h(x_i) + C0)
        w  <- w  + learning_rate * e_i * h(x_i)
        C0 <- C0 + learning_rate * e_i          (only if fit_intercept)

    The paper's pseudo-code reads ``while k <= K_max OR J(W) <= C_th``; that condition never stops
    the loop in the intended way. This implements the intended ``AND J(W) > C_th``.

    Parameters
    ----------
    H, Y : ndarray
        Tree predictions ``(n_samples, n_outputs, n_trees)`` and targets ``(n_samples, n_outputs)``.
    W, c : ndarray
        Starting weights ``(n_outputs, n_trees)`` and intercepts ``(n_outputs,)``. Not modified.
    learning_rate : float
        Step size alpha. LMS is stable only if ``learning_rate < 2 / ||h(x)||^2`` for the samples
        seen; larger values diverge.
    max_iter : int
        Maximum number of epochs (K_max). ``0`` returns the starting weights.
    tol : float
        Cost threshold C_th: stop as soon as ``J(W) <= tol``.
    fit_intercept : bool
        Whether to update the intercept C0.
    shuffle : bool
        Whether to visit samples in a new random order each epoch.
    rng : numpy.random.RandomState
        Source of randomness for shuffling.

    Returns
    -------
    W, c, history
        Fitted weights, intercepts and the cost before and after each epoch.

    Raises
    ------
    FloatingPointError
        If the cost becomes non-finite (the step size is too large for the data).
    """
    W = np.array(W, dtype=np.float64, copy=True)
    c = np.array(c, dtype=np.float64, copy=True)
    n_samples = H.shape[0]
    history = [cost(H, Y, W, c)]
    order = np.arange(n_samples)

    k = 1
    while k <= max_iter and history[-1] > tol:
        if shuffle:
            rng.shuffle(order)
        with np.errstate(over="ignore", invalid="ignore"):
            for i in order:
                h = H[i]
                e = Y[i] - (np.einsum("ot,ot->o", W, h) + c)
                W += learning_rate * e[:, np.newaxis] * h
                if fit_intercept:
                    c += learning_rate * e
            J = cost(H, Y, W, c)
        if not np.isfinite(J):
            bound = 2.0 / float(np.max(np.sum(H**2, axis=2)))
            raise FloatingPointError(
                f"LMS diverged in epoch {k} (cost is not finite). Reduce learning_rate: it is "
                f"{learning_rate:g}, and LMS on this data is stable only below about {bound:.3g} "
                "(2 / max ||h(x)||^2). Scaling the target also helps."
            )
        history.append(J)
        k += 1
    return W, c, history


def _center(
    Ho: FloatArray, yo: FloatArray, fit_intercept: bool
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    if fit_intercept:
        h_mean = Ho.mean(axis=0)
        y_mean = float(yo.mean())
        return Ho - h_mean, yo - y_mean, h_mean, y_mean
    return Ho, yo, np.zeros(Ho.shape[1]), 0.0


def lstsq(
    H: FloatArray,
    Y: FloatArray,
    W: FloatArray,
    c: FloatArray,
    *,
    fit_intercept: bool,
    alpha_ridge: float,
) -> tuple[FloatArray, FloatArray, list[float]]:
    """Closed-form (ridge) least-squares tree weights.

    **Extension, not in the paper.**

    Minimises Eq. 8 plus ``0.5 * alpha_ridge * ||w||^2`` exactly, per output; the intercept is not
    penalised. This is the point that LMS (Algorithm 4.1) converges to when ``alpha_ridge = 0``.

    Parameters
    ----------
    H, Y : ndarray
        Tree predictions ``(n_samples, n_outputs, n_trees)`` and targets ``(n_samples, n_outputs)``.
    W, c : ndarray
        Starting weights and intercepts; used only for the first entry of ``history``.
    fit_intercept : bool
        Whether to fit the intercept C0.
    alpha_ridge : float
        Non-negative L2 penalty on the weights.

    Returns
    -------
    W, c, history
        Fitted weights, intercepts and ``[J(start), J(fitted)]``.
    """
    n_outputs, n_trees = W.shape
    W_new = np.empty((n_outputs, n_trees))
    c_new = np.zeros(n_outputs)
    for o in range(n_outputs):
        Hc, yc, h_mean, y_mean = _center(H[:, o, :], Y[:, o], fit_intercept)
        if alpha_ridge > 0:
            Hc = np.vstack([Hc, np.sqrt(alpha_ridge) * np.eye(n_trees)])
            yc = np.concatenate([yc, np.zeros(n_trees)])
        W_new[o] = np.linalg.lstsq(Hc, yc, rcond=None)[0]
        if fit_intercept:
            c_new[o] = y_mean - float(h_mean @ W_new[o])
    return W_new, c_new, [cost(H, Y, W, c), cost(H, Y, W_new, c_new)]


def nnls(
    H: FloatArray,
    Y: FloatArray,
    W: FloatArray,
    c: FloatArray,
    *,
    fit_intercept: bool,
) -> tuple[FloatArray, FloatArray, list[float]]:
    """Non-negative least-squares tree weights (``w >= 0``).

    **Extension, not in the paper.**

    Uses :func:`scipy.optimize.nnls`. The intercept, if fitted, is unconstrained.

    Parameters
    ----------
    H, Y : ndarray
        Tree predictions ``(n_samples, n_outputs, n_trees)`` and targets ``(n_samples, n_outputs)``.
    W, c : ndarray
        Starting weights and intercepts; used only for the first entry of ``history``.
    fit_intercept : bool
        Whether to fit the intercept C0.

    Returns
    -------
    W, c, history
        Fitted weights, intercepts and ``[J(start), J(fitted)]``.
    """
    n_outputs, n_trees = W.shape
    W_new = np.empty((n_outputs, n_trees))
    c_new = np.zeros(n_outputs)
    for o in range(n_outputs):
        Hc, yc, h_mean, y_mean = _center(H[:, o, :], Y[:, o], fit_intercept)
        W_new[o] = _scipy_nnls(Hc, yc)[0]
        if fit_intercept:
            c_new[o] = y_mean - float(h_mean @ W_new[o])
    return W_new, c_new, [cost(H, Y, W, c), cost(H, Y, W_new, c_new)]
