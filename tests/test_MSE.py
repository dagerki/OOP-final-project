from mini_ml.metrics import MSE
import pytest 
import numpy as np

def test_mse_1D() -> None:
    # Test with 1D array
    y_true_1D = [1, 2, 3, 4]
    y_pred_1D = [5, 6, 7, 8]
    actual_1D = MSE(y_pred_1D, y_true_1D)
    expected_1D = 16
    np.testing.assert_allclose(actual_1D, expected_1D)

def test_mse_2D() -> None:
    #Test with 2D array 
    y_true_2D = [[1,2],[3,4]]
    y_pred_2D = [[5,6],[7,8]]
    actual_2D = MSE(y_pred_2D, y_true_2D)
    expected_2D = 16
    np.testing.assert_allclose(actual_2D, expected_2D)


def test_mse_10D() -> None:
    # Test with 10D array
    y_true_10D = np.full((2,) * 10, 1.0)
    y_pred_10D = np.full((2,) * 10, 5.0)

    with pytest.raises(ValueError, match="Expected a 1D or 2D array"):
        MSE(y_pred_10D, y_true_10D)


def test_mse_empty() -> None:
    with pytest.raises(ValueError, match="X must not be empty"):
        MSE([], [])


def test_mse_nan() -> None:
    with pytest.raises(ValueError, match="X contains NaN"):
        MSE([1, np.nan], [1, 2])