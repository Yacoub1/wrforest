"""Weighted Random Forest regressor (paper §4.2, Eq. 7-8, Algorithm 4.1)."""

from __future__ import annotations

import warnings
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from wrforest import _solvers

__all__ = ["WeightedRandomForestRegressor"]

_EstimatorT = TypeVar("_EstimatorT", bound="WeightedRandomForestRegressor")
_SEED_MAX = int(np.iinfo(np.int32).max)
_RESERVED_FOREST_PARAMS = ("n_estimators", "random_state")


class WeightedRandomForestRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """Random forest whose trees are combined with learned weights (WRF).

    A standard random forest (paper Eq. 6) averages its ``T`` trees. A Weighted Random Forest
    gives each tree ``j`` its own weight ``w_j`` and adds an intercept ``C0`` (paper Eq. 7)::

        P*(x) = sum_j w_j * h_j(x) + C0

    The weights minimise the squared error J(W) of paper Eq. 8 on a dataset **separate** from the
    one used to grow the trees, by least-mean-squares / stochastic gradient descent (paper
    Algorithm 4.1). The weights start at ``w_j = 1/T`` and ``C0 = 0``, so before any weight update
    the WRF predicts exactly what the random forest predicts (this initialisation is chosen for
    this library; the paper does not specify one).

    Method from: A. Al-Yacoub, Y.C. Zhao, W. Eaton, Y.M. Goh, N. Lohse, *Improving human robot
    collaboration through Force/Torque based learning for object manipulation*, Robotics and
    Computer-Integrated Manufacturing 69 (2021) 102111, https://doi.org/10.1016/j.rcim.2020.102111.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees ``T`` per forest.
    forest_params : dict, optional
        Extra keyword arguments for :class:`sklearn.ensemble.RandomForestRegressor`, for example
        ``{"max_features": 3, "min_samples_leaf": 2}``. ``n_estimators`` and ``random_state`` are
        set through this estimator's own parameters and may not appear here.
    multioutput : {"separate", "shared"}, default="separate"
        ``"separate"`` grows one forest per output column, as in the paper (one model per axis).
        ``"shared"`` grows a single multi-output forest; each output still gets its own tree
        weights. ``"shared"`` is an extension.
    weight_solver : {"lms", "lstsq", "nnls"}, default="lms"
        How the tree weights are fitted. ``"lms"`` is the paper's Algorithm 4.1. **Extensions:**
        ``"lstsq"`` solves the least-squares problem in closed form; ``"nnls"`` constrains the
        weights to be non-negative. All three accept the ``alpha_ridge`` penalty.
    learning_rate : float or "auto", default="auto"
        LMS step size alpha, constant during the fit as in Algorithm 4.1. Fixed-step LMS is stable
        only if ``learning_rate < 2 / ||h(x)||^2``, where ``h(x)`` is the vector of tree
        predictions (plus 1 for the intercept). ``"auto"`` sets
        ``learning_rate = 1 / max_i ||h(x_i)||^2`` on the weight-fitting data, half that bound,
        so it adapts to the scale of the target. With a ridge penalty, ``alpha_ridge / n`` is
        added to that squared norm, which keeps the penalised update stable. The paper gives no
        value for alpha; ``"auto"`` is chosen for this library (owner decision 2026-12-21). The
        value used is stored in ``learning_rate_``. Used by ``"lms"`` and
        :meth:`partial_fit_weights`.
    learning_rate_decay : float, default=0.0
        **Extension, not in the paper.** In LMS epoch ``k`` the step is
        ``learning_rate / (1 + learning_rate_decay * (k - 1))``. ``0`` keeps the paper's constant
        step. With a constant step the weights keep wandering around the least-squares solution
        and can grow large; a decaying step lets them settle. :meth:`partial_fit_weights`
        continues the schedule, counting epochs with ``n_iter_``.
    max_iter : int, default=100
        Maximum number of LMS epochs (K_max).
    tol : float, default=0.0
        LMS stops early once the cost J(W) (Eq. 8, summed over outputs) is ``<= tol`` (C_th).
        The paper's pseudo-code writes the loop condition as ``k <= K_max OR J(W) <= C_th``; the
        intended ``k <= K_max AND J(W) > C_th`` is implemented.
    fit_intercept : bool, default=True
        Whether to fit the intercept ``C0``.
    alpha_ridge : float, default=0.0
        **Extension, not in the paper.** Adds ``0.5 * alpha_ridge * ||w - w_ref||^2`` per output to
        the cost of Eq. 8, for every weight solver and for :meth:`partial_fit_weights`; the
        intercept is not penalised. ``0`` gives the paper's cost. The penalty is on the sum of
        squared errors (not the mean), so a suitable value grows with the number of samples and
        the square of the target scale.
    ridge_target : {"zero", "uniform"}, default="zero"
        **Extension.** The weights ``w_ref`` that ``alpha_ridge`` pulls towards: ``"zero"`` gives
        classic ridge regression; ``"uniform"`` gives ``1/T``, the random forest, so that a large
        ``alpha_ridge`` falls back to the plain forest average (with a fitted intercept).
    weight_fraction : float, default=0.3
        Used only when :meth:`fit` gets no ``X_weight``: the **last** ``weight_fraction`` of the
        rows (a contiguous block, not a random sample, because time-series rows are correlated)
        are held out to fit the weights and the rest grow the trees.
    shuffle : bool, default=True
        Whether LMS visits samples in a new random order each epoch.
    random_state : int, RandomState instance or None, default=None
        Controls the forests and the LMS shuffling. Pass an int for reproducible results.

    Attributes
    ----------
    forests_ : list of RandomForestRegressor
        One forest per output (``"separate"``) or a single forest (``"shared"``).
    weights_ : ndarray of shape (n_outputs, n_estimators)
        Tree weights ``w_j`` for each output.
    intercept_ : ndarray of shape (n_outputs,)
        Intercepts ``C0`` for each output.
    weight_history_ : list of float
        Cost J(W) (Eq. 8, summed over outputs) on the weight-fitting data: first at the starting
        weights, then after each epoch. Closed-form solvers record the start and the solution.
        :meth:`partial_fit_weights` appends one value per call.
    learning_rate_ : float
        Step size used by the last LMS fit (``nan`` before any LMS fit).
    n_iter_ : int
        Number of weight-fitting epochs run; 1 for the closed-form solvers.
    n_outputs_ : int
        Number of target columns.
    n_features_in_ : int
        Number of features seen during :meth:`fit`.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names seen during :meth:`fit`, when ``X`` has string column names.

    Examples
    --------
    >>> import numpy as np
    >>> from wrforest import WeightedRandomForestRegressor
    >>> rng = np.random.default_rng(0)
    >>> X = rng.uniform(-1, 1, size=(400, 3))
    >>> y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    >>> model = WeightedRandomForestRegressor(n_estimators=20, random_state=0)
    >>> model = model.fit(X[:300], y[:300], X_weight=X[300:], y_weight=y[300:])
    >>> model.predict(X[:2]).shape
    (2,)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        forest_params: dict[str, Any] | None = None,
        multioutput: Literal["separate", "shared"] = "separate",
        weight_solver: Literal["lms", "lstsq", "nnls"] = "lms",
        learning_rate: float | Literal["auto"] = "auto",
        max_iter: int = 100,
        tol: float = 0.0,
        fit_intercept: bool = True,
        alpha_ridge: float = 0.0,
        ridge_target: Literal["zero", "uniform"] = "zero",
        learning_rate_decay: float = 0.0,
        weight_fraction: float = 0.3,
        shuffle: bool = True,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.forest_params = forest_params
        self.multioutput = multioutput
        self.weight_solver = weight_solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.alpha_ridge = alpha_ridge
        self.ridge_target = ridge_target
        self.learning_rate_decay = learning_rate_decay
        self.weight_fraction = weight_fraction
        self.shuffle = shuffle
        self.random_state = random_state

    # ------------------------------------------------------------------ sklearn plumbing

    def __sklearn_tags__(self) -> Any:
        """Declare multi-output support to scikit-learn."""
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags

    def _validate_params_values(self) -> None:
        if not isinstance(self.n_estimators, (int, np.integer)) or self.n_estimators < 1:
            raise ValueError(f"n_estimators must be a positive integer; got {self.n_estimators!r}.")
        if self.multioutput not in ("separate", "shared"):
            raise ValueError(
                f"multioutput must be 'separate' or 'shared'; got {self.multioutput!r}."
            )
        if self.weight_solver not in ("lms", "lstsq", "nnls"):
            raise ValueError(
                f"weight_solver must be 'lms', 'lstsq' or 'nnls'; got {self.weight_solver!r}."
            )
        if not (
            (isinstance(self.learning_rate, str) and self.learning_rate == "auto")
            or (isinstance(self.learning_rate, (int, float)) and self.learning_rate > 0)
        ):
            raise ValueError(f"learning_rate must be > 0 or 'auto'; got {self.learning_rate!r}.")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 0:
            raise ValueError(f"max_iter must be a non-negative integer; got {self.max_iter!r}.")
        if self.alpha_ridge < 0:
            raise ValueError(f"alpha_ridge must be >= 0; got {self.alpha_ridge!r}.")
        if self.ridge_target not in ("zero", "uniform"):
            raise ValueError(
                f"ridge_target must be 'zero' or 'uniform'; got {self.ridge_target!r}."
            )
        if self.learning_rate_decay < 0:
            raise ValueError(f"learning_rate_decay must be >= 0; got {self.learning_rate_decay!r}.")
        if not 0 < self.weight_fraction < 1:
            raise ValueError(f"weight_fraction must be in (0, 1); got {self.weight_fraction!r}.")
        reserved = [k for k in _RESERVED_FOREST_PARAMS if k in (self.forest_params or {})]
        if reserved:
            raise ValueError(
                f"forest_params may not contain {reserved}; use this estimator's own parameters."
            )

    def _validate_y(self, y: ArrayLike, n_samples: int) -> NDArray[np.float64]:
        Y = np.asarray(y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[:, np.newaxis]
        if Y.ndim != 2 or Y.shape[0] != n_samples:
            raise ValueError(
                f"y must have shape ({n_samples},) or ({n_samples}, n_outputs); got {Y.shape}."
            )
        if not np.all(np.isfinite(Y)):
            raise ValueError("Input y contains NaN or infinity.")
        return Y

    # ------------------------------------------------------------------ fitting

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        X_weight: ArrayLike | None = None,
        y_weight: ArrayLike | None = None,
    ) -> WeightedRandomForestRegressor:
        """Grow the forest(s) on ``(X, y)`` and fit the tree weights on ``(X_weight, y_weight)``.

        Implements paper §4.2: trees and weights are learned from different data. If no weight
        set is given, the last ``weight_fraction`` of the rows of ``X`` is held out as a
        contiguous block for the weights and a warning is emitted.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training inputs for the trees.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Training targets for the trees.
        X_weight : array-like of shape (n_weight_samples, n_features), optional
            Inputs for fitting the tree weights (Eq. 8). Must be given together with ``y_weight``.
        y_weight : array-like of shape (n_weight_samples,) or (n_weight_samples, n_outputs)
            Targets for fitting the tree weights.

        Returns
        -------
        self : WeightedRandomForestRegressor
            The fitted estimator.
        """
        self._validate_params_values()
        if (X_weight is None) != (y_weight is None):
            raise ValueError("X_weight and y_weight must be given together.")

        X_arr, y_arr = validate_data(
            self, X, y, multi_output=True, y_numeric=True, dtype=np.float64
        )
        Y = self._validate_y(y_arr, X_arr.shape[0])
        self._y_1d = np.asarray(y_arr).ndim == 1

        if X_weight is None:
            n_samples = X_arr.shape[0]
            if n_samples < 2:
                raise ValueError(
                    f"Fitting without X_weight needs at least 2 samples; got {n_samples} sample."
                )
            n_weight = min(max(1, round(self.weight_fraction * n_samples)), n_samples - 1)
            warnings.warn(
                "No X_weight given: fitting the tree weights on the last "
                f"{n_weight} of {n_samples} rows. A separate weight-fitting dataset is "
                "recommended (paper §4.2).",
                UserWarning,
                stacklevel=2,
            )
            X_tree, Y_tree = X_arr[:-n_weight], Y[:-n_weight]
            X_w, Y_w = X_arr[-n_weight:], Y[-n_weight:]
        else:
            X_tree, Y_tree = X_arr, Y
            X_w = validate_data(self, X_weight, reset=False, dtype=np.float64)
            Y_w = self._validate_y(np.asarray(y_weight), X_w.shape[0])
            if Y_w.shape[1] != Y.shape[1]:
                raise ValueError(f"y_weight has {Y_w.shape[1]} output(s) but y has {Y.shape[1]}.")

        self.n_outputs_ = Y.shape[1]
        rng = check_random_state(self.random_state)
        params = dict(self.forest_params or {})
        if self.multioutput == "separate":
            targets = [Y_tree[:, o] for o in range(self.n_outputs_)]
        else:
            targets = [Y_tree[:, 0] if self.n_outputs_ == 1 else Y_tree]
        self.forests_ = [
            RandomForestRegressor(
                n_estimators=self.n_estimators,
                random_state=int(rng.randint(_SEED_MAX)),
                **params,
            ).fit(X_tree, target)
            for target in targets
        ]
        self._weight_rng = np.random.RandomState(int(rng.randint(_SEED_MAX)))
        self._fit_weights_arrays(X_w, Y_w)
        return self

    def _init_weights(self) -> None:
        n_trees = len(self.forests_[0].estimators_)
        self.weights_ = np.full((self.n_outputs_, n_trees), 1.0 / n_trees)
        self.intercept_ = np.zeros(self.n_outputs_)
        self.weight_history_: list[float] = []
        self.n_iter_ = 0
        self.learning_rate_ = float("nan")

    def _resolve_learning_rate(self, H: NDArray[np.float64]) -> float:
        """Return the LMS step; ``"auto"`` is ``1 / (max ||[h(x), 1]||^2 + alpha_ridge / n)``."""
        if isinstance(self.learning_rate, str):
            sq_norm = float(np.max(np.sum(H**2, axis=2))) + float(self.fit_intercept)
            sq_norm += float(self.alpha_ridge) / max(H.shape[0], 1)
            rate = 1.0 / sq_norm if sq_norm > 0 else 1.0
        else:
            rate = float(self.learning_rate)
        self.learning_rate_ = rate
        return rate

    def _ridge_reference(self) -> NDArray[np.float64]:
        """Return ``w_ref`` for the ridge penalty: zeros or the uniform weights ``1/T``."""
        n_trees = self.weights_.shape[1]
        fill = 0.0 if self.ridge_target == "zero" else 1.0 / n_trees
        return np.full((self.n_outputs_, n_trees), fill)

    def _fit_weights_arrays(self, X: NDArray[np.float64], Y: NDArray[np.float64]) -> None:
        self._init_weights()
        H = self._tree_predictions(X)
        alpha, W_ref = float(self.alpha_ridge), self._ridge_reference()
        if self.weight_solver == "lms":
            W, c, history = _solvers.lms(
                H,
                Y,
                self.weights_,
                self.intercept_,
                learning_rate=self._resolve_learning_rate(H),
                max_iter=self.max_iter,
                tol=self.tol,
                fit_intercept=self.fit_intercept,
                shuffle=self.shuffle,
                rng=self._weight_rng,
                learning_rate_decay=float(self.learning_rate_decay),
                alpha_ridge=alpha,
                W_ref=W_ref,
            )
        elif self.weight_solver == "lstsq":
            W, c, history = _solvers.lstsq(
                H,
                Y,
                self.weights_,
                self.intercept_,
                fit_intercept=self.fit_intercept,
                alpha_ridge=alpha,
                W_ref=W_ref,
            )
        else:
            W, c, history = _solvers.nnls(
                H,
                Y,
                self.weights_,
                self.intercept_,
                fit_intercept=self.fit_intercept,
                alpha_ridge=alpha,
                W_ref=W_ref,
            )
        self.weights_, self.intercept_, self.weight_history_ = W, c, history
        self.n_iter_ = len(history) - 1

    def fit_weights(self, X: ArrayLike, y: ArrayLike) -> WeightedRandomForestRegressor:
        """Re-fit the tree weights on new data, keeping the trees (paper Eq. 8, Algorithm 4.1).

        The weights are reset to ``1/T`` and the intercept to 0 before fitting with
        ``weight_solver``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs of the weight-fitting data.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Targets of the weight-fitting data.

        Returns
        -------
        self : WeightedRandomForestRegressor
            The estimator with new weights.
        """
        check_is_fitted(self, "forests_")
        self._validate_params_values()
        X_arr, Y = self._validate_weight_data(X, y)
        self._weight_rng = check_random_state(self.random_state)
        self._fit_weights_arrays(X_arr, Y)
        return self

    def partial_fit_weights(self, X: ArrayLike, y: ArrayLike) -> WeightedRandomForestRegressor:
        """Run one LMS epoch on ``(X, y)``, starting from the current weights.

        **Extension, not in the paper.** Updating the weights while the model is in use is the
        online weighting that the paper names as future work. The update rule is that of
        Algorithm 4.1 with ``learning_rate``, ``fit_intercept`` and ``shuffle``, whatever
        ``weight_solver`` is, plus the extensions ``learning_rate_decay`` (epoch ``k`` is
        ``n_iter_ + 1``) and ``alpha_ridge`` (the full penalty applies to each batch). Each call
        appends the cost on its batch after the update to ``weight_history_`` (preceded, if the
        history is empty, by the cost before it) and adds 1 to ``n_iter_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New inputs.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            New targets.

        Returns
        -------
        self : WeightedRandomForestRegressor
            The estimator with updated weights.
        """
        check_is_fitted(self, "forests_")
        X_arr, Y = self._validate_weight_data(X, y)
        if not hasattr(self, "_weight_rng"):
            self._weight_rng = check_random_state(self.random_state)
        self._validate_params_values()
        H = self._tree_predictions(X_arr)
        W, c, history = _solvers.lms(
            H,
            Y,
            self.weights_,
            self.intercept_,
            learning_rate=self._resolve_learning_rate(H),
            max_iter=1,
            tol=-np.inf,
            fit_intercept=self.fit_intercept,
            shuffle=self.shuffle,
            rng=self._weight_rng,
            learning_rate_decay=float(self.learning_rate_decay),
            first_epoch=self.n_iter_ + 1,
            alpha_ridge=float(self.alpha_ridge),
            W_ref=self._ridge_reference(),
        )
        self.weights_, self.intercept_ = W, c
        if not self.weight_history_:
            self.weight_history_.append(history[0])
        self.weight_history_.append(history[-1])
        self.n_iter_ += 1
        return self

    def _validate_weight_data(
        self, X: ArrayLike, y: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        X_arr = validate_data(self, X, reset=False, dtype=np.float64)
        Y = self._validate_y(y, X_arr.shape[0])
        if Y.shape[1] != self.n_outputs_:
            raise ValueError(f"y has {Y.shape[1]} output(s); the model has {self.n_outputs_}.")
        return X_arr, Y

    @classmethod
    def from_forest(
        cls: type[_EstimatorT], forest: RandomForestRegressor, **kwargs: Any
    ) -> _EstimatorT:
        """Wrap an already fitted random forest so that its tree weights can be learned.

        The returned estimator uses ``multioutput="shared"`` with the given forest and starts with
        weights ``1/T`` and intercept 0, so it predicts exactly like ``forest`` until
        :meth:`fit_weights` or :meth:`partial_fit_weights` is called. Calling :meth:`fit` on it
        grows new forests and discards the wrapped one.

        Parameters
        ----------
        forest : RandomForestRegressor
            A fitted forest. It is used as is, not copied.
        **kwargs
            Other constructor parameters (for example ``weight_solver``, ``learning_rate``).
            ``n_estimators`` and ``multioutput`` are taken from the forest.

        Returns
        -------
        WeightedRandomForestRegressor
            A fitted estimator wrapping ``forest``.
        """
        check_is_fitted(forest)
        clash = [k for k in ("n_estimators", "multioutput") if k in kwargs]
        if clash:
            raise ValueError(f"{clash} are taken from the forest and may not be passed.")
        model = cls(n_estimators=len(forest.estimators_), multioutput="shared", **kwargs)
        model.forests_ = [forest]
        model.n_outputs_ = int(forest.n_outputs_)
        model.n_features_in_ = int(forest.n_features_in_)
        if hasattr(forest, "feature_names_in_"):
            model.feature_names_in_ = forest.feature_names_in_
        model._y_1d = model.n_outputs_ == 1
        model._init_weights()
        return model

    # ------------------------------------------------------------------ prediction

    def _tree_predictions(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return H(X) with shape (n_samples, n_outputs, n_trees) for validated X."""
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        if self.multioutput == "separate":
            per_output = [
                np.stack([t.predict(X32, check_input=False) for t in f.estimators_], axis=-1)
                for f in self.forests_
            ]
            return np.stack(per_output, axis=1).astype(np.float64, copy=False)
        forest = self.forests_[0]
        preds = np.stack([t.predict(X32, check_input=False) for t in forest.estimators_], axis=-1)
        if preds.ndim == 2:  # single-output forest: (n_samples, n_trees)
            preds = preds[:, np.newaxis, :]
        return preds.astype(np.float64, copy=False)

    def predict_trees(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the prediction of every tree, H(X) in paper Eq. 8.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples, n_outputs, n_estimators)
            ``H[i, o, j]`` is the prediction of tree ``j`` for output ``o`` on sample ``i``.
        """
        check_is_fitted(self, "forests_")
        X_arr = validate_data(self, X, reset=False, dtype=np.float64)
        return self._tree_predictions(X_arr)

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict with the weighted trees: ``sum_j w_j h_j(x) + C0`` (paper Eq. 7).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Predictions; 1-D if the model was fitted on a 1-D target.
        """
        H = self.predict_trees(X)
        pred: NDArray[np.float64] = np.einsum("not,ot->no", H, self.weights_) + self.intercept_
        return pred[:, 0] if self._y_1d else pred
