import pickle
import warnings

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import parametrize_with_checks

from wrforest import WeightedRandomForestRegressor


def _data(n=300, n_outputs=None, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-1, 1, size=(n, 4))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.05 * rng.normal(size=n)
    if n_outputs is None:
        return X, y
    Y = np.column_stack([y * (k + 1) + X[:, 2] * k for k in range(n_outputs)])
    return X, Y


@parametrize_with_checks([WeightedRandomForestRegressor(n_estimators=10, random_state=0)])
def test_sklearn_compatible(estimator, check):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No X_weight given", category=UserWarning)
        check(estimator)


def test_zero_iterations_equal_random_forest():
    X, y = _data()
    rf = RandomForestRegressor(n_estimators=25, random_state=0).fit(X[:200], y[:200])
    wrf = WeightedRandomForestRegressor.from_forest(rf, max_iter=0)
    wrf.fit_weights(X[200:], y[200:])
    np.testing.assert_array_equal(wrf.weights_, 1 / 25)
    np.testing.assert_array_equal(wrf.intercept_, 0.0)
    np.testing.assert_allclose(wrf.predict(X), rf.predict(X), rtol=0, atol=1e-12)


def test_fit_with_zero_iterations_equals_its_forest():
    X, y = _data()
    wrf = WeightedRandomForestRegressor(n_estimators=15, max_iter=0, random_state=0)
    wrf.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    np.testing.assert_allclose(wrf.predict(X), wrf.forests_[0].predict(X), rtol=0, atol=1e-12)


def test_lms_reduces_weight_cost():
    X, y = _data()
    wrf = WeightedRandomForestRegressor(n_estimators=20, max_iter=20, random_state=0)
    wrf.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    assert len(wrf.weight_history_) == 21
    assert wrf.weight_history_[-1] < wrf.weight_history_[0]


def test_lms_approaches_lstsq_cost():
    X, y = _data()
    kw = dict(n_estimators=10, random_state=0)
    lms = WeightedRandomForestRegressor(max_iter=300, **kw)
    lms.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    ls = WeightedRandomForestRegressor(weight_solver="lstsq", **kw)
    ls.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    assert len(ls.weight_history_) == 2
    assert ls.weight_history_[-1] <= lms.weight_history_[-1]
    assert lms.weight_history_[-1] == pytest.approx(ls.weight_history_[-1], rel=0.1)


def test_tol_stops_before_max_iter():
    X, y = _data()
    wrf = WeightedRandomForestRegressor(n_estimators=10, max_iter=1000, tol=1e12, random_state=0)
    wrf.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    assert len(wrf.weight_history_) == 1


def test_separate_has_one_forest_per_output():
    X, Y = _data(n_outputs=3)
    wrf = WeightedRandomForestRegressor(n_estimators=8, max_iter=5, random_state=0)
    wrf.fit(X[:200], Y[:200], X_weight=X[200:], y_weight=Y[200:])
    assert len(wrf.forests_) == 3
    assert all(f.n_outputs_ == 1 for f in wrf.forests_)
    assert wrf.weights_.shape == (3, 8)
    assert wrf.intercept_.shape == (3,)
    assert wrf.predict(X).shape == (300, 3)
    assert wrf.predict_trees(X).shape == (300, 3, 8)
    assert not np.allclose(wrf.weights_[0], wrf.weights_[1])


def test_separate_outputs_are_independent():
    """Per-output weights do not depend on the other outputs (paper: one model per axis)."""
    X, Y = _data(n_outputs=2)
    kw = dict(n_estimators=8, weight_solver="lstsq", random_state=0)
    both = WeightedRandomForestRegressor(**kw).fit(
        X[:200], Y[:200], X_weight=X[200:], y_weight=Y[200:]
    )
    single = WeightedRandomForestRegressor.from_forest(both.forests_[0], weight_solver="lstsq")
    single.fit_weights(X[200:], Y[200:, 0])
    np.testing.assert_allclose(single.weights_[0], both.weights_[0], atol=1e-10)


def test_shared_uses_one_forest():
    X, Y = _data(n_outputs=3)
    wrf = WeightedRandomForestRegressor(n_estimators=8, multioutput="shared", random_state=0)
    wrf.fit(X[:200], Y[:200], X_weight=X[200:], y_weight=Y[200:])
    assert len(wrf.forests_) == 1
    assert wrf.forests_[0].n_outputs_ == 3
    assert wrf.weights_.shape == (3, 8)
    assert wrf.predict(X).shape == (300, 3)


def test_shared_single_output():
    X, y = _data()
    wrf = WeightedRandomForestRegressor(n_estimators=8, multioutput="shared", random_state=0)
    wrf.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    assert wrf.predict(X).shape == (300,)


def test_reproducible():
    X, y = _data()
    a = WeightedRandomForestRegressor(n_estimators=10, max_iter=5, random_state=42)
    b = WeightedRandomForestRegressor(n_estimators=10, max_iter=5, random_state=42)
    a.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    b.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    np.testing.assert_array_equal(a.weights_, b.weights_)
    np.testing.assert_array_equal(a.intercept_, b.intercept_)


def test_tail_split_warns_and_is_contiguous():
    X, y = _data(n=100)
    wrf = WeightedRandomForestRegressor(n_estimators=5, weight_fraction=0.3, random_state=0)
    with pytest.warns(UserWarning, match="last 30 of 100 rows"):
        wrf.fit(X, y)
    # Trees were grown on the first 70 rows only.
    assert wrf.forests_[0].estimators_[0].tree_.n_node_samples[0] <= 70
    # The weights were fitted on the last 30 rows: closed-form weights on X[70:] match exactly.
    wrf_ls = WeightedRandomForestRegressor(
        n_estimators=5, weight_solver="lstsq", weight_fraction=0.3, random_state=0
    )
    with pytest.warns(UserWarning):
        wrf_ls.fit(X, y)
    ref = WeightedRandomForestRegressor.from_forest(wrf_ls.forests_[0], weight_solver="lstsq")
    ref.fit_weights(X[70:], y[70:])
    np.testing.assert_allclose(wrf_ls.weights_, ref.weights_, atol=1e-10)


def test_fit_with_one_sample_raises():
    with pytest.raises(ValueError, match="1 sample"):
        WeightedRandomForestRegressor(n_estimators=2).fit(np.zeros((1, 2)), np.zeros(1))


def test_fit_weights_resets_and_refits():
    X, y = _data()
    wrf = WeightedRandomForestRegressor(n_estimators=10, max_iter=5, random_state=0)
    wrf.fit(X[:150], y[:150], X_weight=X[150:225], y_weight=y[150:225])
    first = wrf.weights_.copy()
    wrf.fit_weights(X[225:], y[225:])
    assert len(wrf.weight_history_) == 6
    assert not np.allclose(first, wrf.weights_)


def test_partial_fit_weights_appends_history():
    X, y = _data()
    rf = RandomForestRegressor(n_estimators=10, random_state=0).fit(X[:200], y[:200])
    wrf = WeightedRandomForestRegressor.from_forest(rf, random_state=0)
    for start in range(200, 300, 25):
        wrf.partial_fit_weights(X[start : start + 25], y[start : start + 25])
    assert len(wrf.weight_history_) == 1 + 4
    assert wrf.n_iter_ == 4
    assert not np.allclose(wrf.weights_, 0.1)


def test_from_forest_multioutput_and_feature_names():
    pd = pytest.importorskip("pandas")
    X, Y = _data(n_outputs=2)
    Xdf = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    rf = RandomForestRegressor(n_estimators=5, random_state=0).fit(Xdf, Y)
    wrf = WeightedRandomForestRegressor.from_forest(rf)
    np.testing.assert_allclose(wrf.predict(Xdf), rf.predict(Xdf), atol=1e-12)
    assert list(wrf.feature_names_in_) == ["a", "b", "c", "d"]


def test_from_forest_rejects_unfitted_and_clashing_args():
    with pytest.raises(NotFittedError):
        WeightedRandomForestRegressor.from_forest(RandomForestRegressor())
    X, y = _data()
    rf = RandomForestRegressor(n_estimators=3, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="taken from the forest"):
        WeightedRandomForestRegressor.from_forest(rf, n_estimators=5)


def test_unfitted_methods_raise():
    X, y = _data(n=10)
    wrf = WeightedRandomForestRegressor()
    for call in (wrf.predict, wrf.predict_trees):
        with pytest.raises(NotFittedError):
            call(X)
    for call in (wrf.fit_weights, wrf.partial_fit_weights):
        with pytest.raises(NotFittedError):
            call(X, y)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"n_estimators": 0}, "n_estimators"),
        ({"multioutput": "joint"}, "multioutput"),
        ({"weight_solver": "adam"}, "weight_solver"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": "fast"}, "learning_rate"),
        ({"max_iter": -1}, "max_iter"),
        ({"alpha_ridge": -1.0}, "alpha_ridge"),
        ({"ridge_target": "rf"}, "ridge_target"),
        ({"learning_rate_decay": -0.5}, "learning_rate_decay"),
        ({"weight_fraction": 1.0}, "weight_fraction"),
        ({"forest_params": {"n_estimators": 3}}, "forest_params"),
    ],
)
def test_invalid_params_raise(params, match):
    X, y = _data(n=20)
    with pytest.raises(ValueError, match=match):
        WeightedRandomForestRegressor(**params).fit(X, y, X_weight=X, y_weight=y)


def test_weight_data_validation():
    X, y = _data(n=40)
    wrf = WeightedRandomForestRegressor(n_estimators=3, max_iter=1)
    with pytest.raises(ValueError, match="together"):
        wrf.fit(X, y, X_weight=X)
    with pytest.raises(ValueError, match="output"):
        wrf.fit(X, y, X_weight=X, y_weight=np.column_stack([y, y]))
    wrf.fit(X, y, X_weight=X, y_weight=y)
    with pytest.raises(ValueError, match="output"):
        wrf.fit_weights(X, np.column_stack([y, y]))
    with pytest.raises(ValueError, match="shape"):
        wrf.fit_weights(X, y[:-1])
    with pytest.raises(ValueError, match="NaN"):
        wrf.fit_weights(X, np.full_like(y, np.nan))


def test_forest_params_are_used():
    X, y = _data()
    wrf = WeightedRandomForestRegressor(
        n_estimators=4, forest_params={"max_depth": 2}, max_iter=1, random_state=0
    )
    wrf.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    assert all(t.get_depth() <= 2 for t in wrf.forests_[0].estimators_)


def test_nnls_solver_and_pickle():
    X, y = _data()
    wrf = WeightedRandomForestRegressor(n_estimators=10, weight_solver="nnls", random_state=0)
    wrf.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    assert np.all(wrf.weights_ >= 0)
    restored = pickle.loads(pickle.dumps(wrf))
    np.testing.assert_array_equal(restored.predict(X), wrf.predict(X))


def test_auto_learning_rate_adapts_to_target_scale():
    """'auto' keeps fixed-step LMS stable for large targets, where 1e-3 diverges."""
    X, y = _data()
    y = 1e3 * y
    fit_kw = dict(X_weight=X[200:], y_weight=y[200:])
    auto = WeightedRandomForestRegressor(n_estimators=10, max_iter=10, random_state=0)
    auto.fit(X[:200], y[:200], **fit_kw)
    H = auto.predict_trees(X[200:])
    assert auto.learning_rate_ == pytest.approx(1 / (np.max(np.sum(H**2, axis=2)) + 1))
    assert auto.weight_history_[-1] < auto.weight_history_[0]
    fixed = WeightedRandomForestRegressor(
        n_estimators=10, max_iter=10, learning_rate=1e-3, random_state=0
    )
    with pytest.raises(FloatingPointError, match="learning_rate"):
        fixed.fit(X[:200], y[:200], **fit_kw)


def test_fixed_learning_rate_is_recorded():
    X, y = _data()
    wrf = WeightedRandomForestRegressor(n_estimators=5, max_iter=1, learning_rate=1e-4)
    wrf.fit(X[:200], y[:200], X_weight=X[200:], y_weight=y[200:])
    assert wrf.learning_rate_ == 1e-4


@pytest.mark.parametrize("solver", ["lms", "lstsq", "nnls"])
def test_strong_uniform_ridge_falls_back_to_forest(solver):
    X, y = _data(n=200)
    wrf = WeightedRandomForestRegressor(
        n_estimators=10,
        weight_solver=solver,
        alpha_ridge=1e9,
        ridge_target="uniform",
        learning_rate_decay=1.0,
        random_state=0,
    ).fit(X[:120], y[:120], X_weight=X[120:], y_weight=y[120:])
    np.testing.assert_allclose(wrf.weights_, 0.1, atol=1e-4)


def test_uniform_ridge_shrinks_weights_towards_forest():
    X, y = _data(n=200)
    common = {"n_estimators": 10, "weight_solver": "lstsq", "random_state": 0}
    data = (X[:120], y[:120])
    weight = {"X_weight": X[120:150], "y_weight": y[120:150]}
    free = WeightedRandomForestRegressor(**common).fit(*data, **weight)
    held = WeightedRandomForestRegressor(**common, alpha_ridge=1.0, ridge_target="uniform")
    held.fit(*data, **weight)
    assert np.abs(held.weights_ - 0.1).sum() < np.abs(free.weights_ - 0.1).sum()


def test_learning_rate_decay_settles_lms():
    X, y = _data(n=300)
    common = {"n_estimators": 10, "max_iter": 50, "random_state": 0}
    data = (X[:200], y[:200])
    weight = {"X_weight": X[200:], "y_weight": y[200:]}
    const = WeightedRandomForestRegressor(**common).fit(*data, **weight)
    decay = WeightedRandomForestRegressor(**common, learning_rate_decay=1.0).fit(*data, **weight)
    # With a 1/k step the cost changes less and less from epoch to epoch.
    assert (
        np.abs(np.diff(decay.weight_history_[-10:])).max()
        < np.abs(np.diff(const.weight_history_[-10:])).max()
    )


def test_defaults_are_the_paper_algorithm():
    wrf = WeightedRandomForestRegressor()
    assert wrf.alpha_ridge == 0.0
    assert wrf.learning_rate_decay == 0.0
    assert wrf.weight_solver == "lms"


def test_partial_fit_weights_continues_decay_schedule():
    X, y = _data(n=200)
    common = {"n_estimators": 5, "max_iter": 0, "shuffle": False, "random_state": 0}
    data = (X[:100], y[:100])
    weight = {"X_weight": X[100:], "y_weight": y[100:]}
    a = WeightedRandomForestRegressor(**common, learning_rate=1e-3, learning_rate_decay=1.0)
    a.fit(*data, **weight)
    b = WeightedRandomForestRegressor(**common, learning_rate=1e-3).fit(*data, **weight)
    for _ in range(2):
        a.partial_fit_weights(X[100:], y[100:])
    b.partial_fit_weights(X[100:], y[100:])
    b.set_params(learning_rate=0.5e-3).partial_fit_weights(X[100:], y[100:])
    np.testing.assert_allclose(a.weights_, b.weights_)
