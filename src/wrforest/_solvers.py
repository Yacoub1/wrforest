"""Solvers for the tree weights of a Weighted Random Forest.

All solvers work on the tree-prediction tensor ``H`` of shape ``(n_samples, n_outputs, n_trees)``
(``H[i, o, j]`` = prediction of tree ``j`` for output ``o`` on sample ``i``) and the target ``Y`` of
shape ``(n_samples, n_outputs)``. Each output has its own weight vector and intercept: output ``o``
is predicted as ``H[:, o, :] @ W[o] + c[o]`` (paper Eq. 7).

Each solver returns ``(W, c, history)``, where ``history`` holds the cost J(W) of paper Eq. 8,
``J = 0.5 * sum of squared residuals`` summed over outputs, first at the starting weights and then
after every epoch (closed-form solvers count as one epoch).

The ridge penalty ``0.5 * alpha_ridge * ||w - w_ref||^2`` (per output; the intercept is never
penalised) and the decaying LMS step are **extensions, not in the paper**. ``history`` always
records the unpenalised cost of Eq. 8.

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
    learning_rate_decay: float = 0.0,
    first_epoch: int = 1,
    alpha_ridge: float = 0.0,
    W_ref: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, list[float]]:
    """Fit tree weights by least-mean-squares / stochastic gradient descent (paper Algorithm 4.1).

    For each epoch, while ``k <= max_iter`` **and** ``J(W) > tol``, every sample ``i`` (in shuffled
    order if ``shuffle``) updates, independently for each output::

        e_i = y_i - (w . h(x_i) + C0)
        w  <- w  + a_k * (e_i * h(x_i) - (alpha_ridge / n) * (w - w_ref))
        C0 <- C0 + a_k * e_i                    (only if fit_intercept)

    with the step ``a_k = learning_rate / (1 + learning_rate_decay * (k - 1))`` in epoch ``k``.
    With the defaults (``learning_rate_decay = 0``, ``alpha_ridge = 0``) this is Algorithm 4.1
    exactly: a constant step and no penalty. **Extensions, not in the paper:** a positive
    ``learning_rate_decay`` shrinks the step from epoch to epoch (a Robbins-Monro ``1/k`` schedule,
    under which the iterates settle instead of wandering around the minimum); a positive
    ``alpha_ridge`` adds ``0.5 * alpha_ridge * ||w - w_ref||^2`` to the cost, spread evenly over the
    ``n`` samples of an epoch.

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
    learning_rate_decay : float, default=0.0
        Non-negative step decay (extension).
    first_epoch : int, default=1
        Index ``k`` of the first epoch run here, so that a schedule can continue across calls.
    alpha_ridge : float, default=0.0
        Non-negative ridge penalty (extension).
    W_ref : ndarray of shape (n_outputs, n_trees), optional
        Weights the penalty pulls towards; zeros if not given.

    Returns
    -------
    W, c, history
        Fitted weights, intercepts and the cost (Eq. 8, without the penalty) before and after
        each epoch.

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
    W_ref = np.zeros_like(W) if W_ref is None else W_ref
    shrink = alpha_ridge / max(n_samples, 1)

    k = 1
    while k <= max_iter and history[-1] > tol:
        step = learning_rate / (1.0 + learning_rate_decay * (first_epoch + k - 2))
        if shuffle:
            rng.shuffle(order)
        with np.errstate(over="ignore", invalid="ignore"):
            for i in order:
                h = H[i]
                e = Y[i] - (np.einsum("ot,ot->o", W, h) + c)
                grad = e[:, np.newaxis] * h
                if shrink:
                    grad -= shrink * (W - W_ref)
                W += step * grad
                if fit_intercept:
                    c += step * e
            J = cost(H, Y, W, c)
        if not np.isfinite(J):
            bound = 2.0 / (float(np.max(np.sum(H**2, axis=2))) + shrink)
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


def _augment(
    Hc: FloatArray, yc: FloatArray, alpha_ridge: float, w_ref: FloatArray | None
) -> tuple[FloatArray, FloatArray]:
    """Append rows so that least squares on the result adds ``alpha_ridge * ||w - w_ref||^2``."""
    if alpha_ridge <= 0:
        return Hc, yc
    n_trees = Hc.shape[1]
    root = np.sqrt(alpha_ridge)
    target = np.zeros(n_trees) if w_ref is None else root * w_ref
    return np.vstack([Hc, root * np.eye(n_trees)]), np.concatenate([yc, target])


def lstsq(
    H: FloatArray,
    Y: FloatArray,
    W: FloatArray,
    c: FloatArray,
    *,
    fit_intercept: bool,
    alpha_ridge: float,
    W_ref: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, list[float]]:
    """Closed-form (ridge) least-squares tree weights.

    **Extension, not in the paper.**

    Minimises Eq. 8 plus ``0.5 * alpha_ridge * ||w - w_ref||^2`` exactly, per output; the
    intercept is not penalised. This is the point that LMS (Algorithm 4.1) converges to when its
    step decays and it has the same penalty.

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
    W_ref : ndarray of shape (n_outputs, n_trees), optional
        Weights the penalty pulls towards; zeros if not given.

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
        Hc, yc = _augment(Hc, yc, alpha_ridge, None if W_ref is None else W_ref[o])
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
    alpha_ridge: float = 0.0,
    W_ref: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, list[float]]:
    """Non-negative least-squares tree weights (``w >= 0``).

    **Extension, not in the paper.**

    Uses :func:`scipy.optimize.nnls`, optionally with the penalty
    ``0.5 * alpha_ridge * ||w - w_ref||^2``. The intercept, if fitted, is unconstrained and not
    penalised.

    Parameters
    ----------
    H, Y : ndarray
        Tree predictions ``(n_samples, n_outputs, n_trees)`` and targets ``(n_samples, n_outputs)``.
    W, c : ndarray
        Starting weights and intercepts; used only for the first entry of ``history``.
    fit_intercept : bool
        Whether to fit the intercept C0.
    alpha_ridge : float, default=0.0
        Non-negative L2 penalty on the weights.
    W_ref : ndarray of shape (n_outputs, n_trees), optional
        Weights the penalty pulls towards; zeros if not given.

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
        Hc, yc = _augment(Hc, yc, alpha_ridge, None if W_ref is None else W_ref[o])
        W_new[o] = _scipy_nnls(Hc, yc)[0]
        if fit_intercept:
            c_new[o] = y_mean - float(h_mean @ W_new[o])
    return W_new, c_new, [cost(H, Y, W, c), cost(H, Y, W_new, c_new)]
