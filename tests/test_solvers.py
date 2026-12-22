import numpy as np
import pytest

from wrforest import _solvers


def _linear_problem(n=2000, n_outputs=2, n_trees=5, noise=0.01, seed=0):
    rng = np.random.RandomState(seed)
    H = rng.normal(size=(n, n_outputs, n_trees))
    W_true = rng.uniform(0.0, 1.0, size=(n_outputs, n_trees))
    c_true = rng.normal(size=n_outputs)
    Y = np.einsum("not,ot->no", H, W_true) + c_true + noise * rng.normal(size=(n, n_outputs))
    W0 = np.full((n_outputs, n_trees), 1.0 / n_trees)
    return H, Y, W0, np.zeros(n_outputs), W_true, c_true


def _lms(H, Y, W, c, **kw):
    params = dict(
        learning_rate=1e-3,
        max_iter=50,
        tol=0.0,
        fit_intercept=True,
        shuffle=True,
        rng=np.random.RandomState(0),
    )
    params.update(kw)
    return _solvers.lms(H, Y, W, c, **params)


def test_lms_converges_to_lstsq():
    H, Y, W0, c0, _, _ = _linear_problem()
    W_ls, c_ls, _ = _solvers.lstsq(H, Y, W0, c0, fit_intercept=True, alpha_ridge=0.0)
    W, c, history = _lms(H, Y, W0, c0, max_iter=200)
    np.testing.assert_allclose(W, W_ls, atol=5e-3)
    np.testing.assert_allclose(c, c_ls, atol=5e-3)
    assert history[-1] < history[0]


def test_lstsq_recovers_true_weights():
    H, Y, W0, c0, W_true, c_true = _linear_problem(noise=0.0)
    W, c, history = _solvers.lstsq(H, Y, W0, c0, fit_intercept=True, alpha_ridge=0.0)
    np.testing.assert_allclose(W, W_true, atol=1e-10)
    np.testing.assert_allclose(c, c_true, atol=1e-10)
    assert len(history) == 2
    assert history[1] == pytest.approx(0.0, abs=1e-15)


def test_ridge_shrinks_weights():
    H, Y, W0, c0, _, _ = _linear_problem()
    W_plain, *_ = _solvers.lstsq(H, Y, W0, c0, fit_intercept=True, alpha_ridge=0.0)
    W_ridge, *_ = _solvers.lstsq(H, Y, W0, c0, fit_intercept=True, alpha_ridge=1e4)
    assert np.linalg.norm(W_ridge) < np.linalg.norm(W_plain)


def test_nnls_is_non_negative():
    H, Y, W0, c0, _, _ = _linear_problem()
    Y = -Y  # best unconstrained weights are negative
    W, _, _ = _solvers.nnls(H, Y, W0, c0, fit_intercept=True)
    assert np.all(W >= 0)
    W_nf, c_nf, _ = _solvers.nnls(H, Y, W0, c0, fit_intercept=False)
    assert np.all(W_nf >= 0)
    np.testing.assert_array_equal(c_nf, 0.0)


def test_lms_stops_at_max_iter():
    H, Y, W0, c0, _, _ = _linear_problem(n=100)
    _, _, history = _lms(H, Y, W0, c0, max_iter=3, tol=0.0)
    assert len(history) == 1 + 3


def test_lms_stops_early_when_cost_below_tol():
    """Regression test for the pseudo-code's 'OR' loop condition (paper Alg. 4.1, line 4)."""
    H, Y, W0, c0, _, _ = _linear_problem(n=100)
    j0 = _solvers.cost(H, Y, W0, c0)
    # Already below the threshold: no epoch runs, weights untouched.
    W, _, history = _lms(H, Y, W0, c0, max_iter=1000, tol=j0 + 1.0)
    assert history == [j0]
    np.testing.assert_array_equal(W, W0)
    # Threshold reached after a few epochs: stops well before max_iter.
    _, _, full = _lms(H, Y, W0, c0, max_iter=50)
    tol = full[5]
    _, _, history = _lms(H, Y, W0, c0, max_iter=50, tol=tol)
    assert len(history) < len(full)
    assert history[-1] <= tol
    assert all(j > tol for j in history[:-1])


def test_lms_without_intercept_or_shuffle():
    H, Y, W0, c0, _, _ = _linear_problem(n=100)
    W, c, _ = _lms(H, Y, W0, c0, fit_intercept=False, shuffle=False, max_iter=2)
    np.testing.assert_array_equal(c, 0.0)
    W2, _, _ = _lms(H, Y, W0, c0, fit_intercept=False, shuffle=False, max_iter=2)
    np.testing.assert_array_equal(W, W2)


def test_lms_does_not_modify_inputs():
    H, Y, W0, c0, _, _ = _linear_problem(n=50)
    W_before, c_before = W0.copy(), c0.copy()
    _lms(H, Y, W0, c0, max_iter=2)
    np.testing.assert_array_equal(W0, W_before)
    np.testing.assert_array_equal(c0, c_before)


def test_lms_divergence_raises():
    H, Y, W0, c0, _, _ = _linear_problem(n=100)
    with pytest.raises(FloatingPointError, match="learning_rate"):
        _lms(H * 1e3, Y * 1e3, W0, c0, learning_rate=1.0, max_iter=5)


def test_lstsq_ridge_pulls_towards_reference():
    H, Y, W0, c0, _, _ = _linear_problem(n=200)
    W, *_ = _solvers.lstsq(H, Y, W0, c0, fit_intercept=True, alpha_ridge=1e8, W_ref=W0)
    np.testing.assert_allclose(W, W0, atol=1e-4)


def test_nnls_ridge_pulls_towards_reference():
    H, Y, W0, c0, _, _ = _linear_problem(n=200)
    W, *_ = _solvers.nnls(H, Y, W0, c0, fit_intercept=True, alpha_ridge=1e8, W_ref=W0)
    np.testing.assert_allclose(W, W0, atol=1e-4)
    assert np.all(W >= 0)


def test_lms_with_decay_and_ridge_converges_to_ridge_lstsq():
    H, Y, W0, c0, _, _ = _linear_problem(n=500, noise=0.5)
    W_ref = np.full_like(W0, 0.3)
    W_ls, c_ls, _ = _solvers.lstsq(H, Y, W0, c0, fit_intercept=True, alpha_ridge=200.0, W_ref=W_ref)
    W, c, _ = _lms(
        H,
        Y,
        W0,
        c0,
        learning_rate=5e-3,
        learning_rate_decay=0.2,
        max_iter=300,
        alpha_ridge=200.0,
        W_ref=W_ref,
    )
    np.testing.assert_allclose(W, W_ls, atol=1e-2)
    np.testing.assert_allclose(c, c_ls, atol=1e-2)


def test_lms_first_epoch_continues_schedule():
    H, Y, W0, c0, _, _ = _linear_problem(n=100)
    kw = {"shuffle": False, "learning_rate_decay": 0.7}
    W2, c2, _ = _lms(H, Y, W0, c0, max_iter=2, **kw)
    W1, c1, _ = _lms(H, Y, W0, c0, max_iter=1, **kw)
    W1, c1, _ = _lms(H, Y, W1, c1, max_iter=1, first_epoch=2, **kw)
    np.testing.assert_allclose(W1, W2)
    np.testing.assert_allclose(c1, c2)


def test_lms_defaults_have_no_penalty_or_decay():
    H, Y, W0, c0, _, _ = _linear_problem(n=100)
    a = _lms(H, Y, W0, c0, max_iter=3, shuffle=False)
    b = _lms(H, Y, W0, c0, max_iter=3, shuffle=False, learning_rate_decay=0.0, alpha_ridge=0.0)
    np.testing.assert_array_equal(a[0], b[0])
