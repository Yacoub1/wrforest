import numpy as np
import pytest

from wrforest import nrmse


def test_hand_computed_1d():
    y_true = np.array([0.0, 1.0, 2.0, 4.0])
    y_pred = np.array([0.0, 1.0, 2.0, 2.0])
    # errors 0,0,0,2 -> MSE = 1, RMSE = 1; range = 4
    np.testing.assert_allclose(nrmse(y_true, y_pred), [0.25])
    assert nrmse(y_true, y_pred, multioutput="uniform_average") == pytest.approx(0.25)


def test_hand_computed_2d():
    y_true = np.array([[0.0, 10.0], [2.0, 20.0]])
    y_pred = np.array([[1.0, 10.0], [1.0, 30.0]])
    # col 0: RMSE 1, range 2 -> 0.5 ; col 1: RMSE sqrt(50), range 10
    expected = [0.5, np.sqrt(50) / 10]
    np.testing.assert_allclose(nrmse(y_true, y_pred), expected)
    assert nrmse(y_true, y_pred, multioutput="uniform_average") == pytest.approx(np.mean(expected))


def test_constant_target_raises():
    with pytest.raises(ValueError, match="constant"):
        nrmse(np.ones(5), np.zeros(5))


@pytest.mark.parametrize(
    ("y_true", "y_pred", "match"),
    [
        (np.zeros(3), np.zeros(4), "different shapes"),
        (np.zeros(0), np.zeros(0), "non-empty"),
        (np.array([0.0, np.nan]), np.zeros(2), "finite"),
    ],
)
def test_invalid_input_raises(y_true, y_pred, match):
    with pytest.raises(ValueError, match=match):
        nrmse(y_true, y_pred)


def test_invalid_multioutput_raises():
    with pytest.raises(ValueError, match="multioutput"):
        nrmse([0.0, 1.0], [0.0, 1.0], multioutput="variance_weighted")  # type: ignore[arg-type]
