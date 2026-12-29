import numpy as np
from mini_ml.preprocessing.standard_scaler import StandardScaler
import pytest
from numpy.typing import ArrayLike

def test_standard_scaler_constant_column() -> None:
    test_array = np.array([[1.0, 10.0], [3.0, 10.0]])
    scaler = StandardScaler()
    actual = scaler.fit_transform(test_array)
    expected = [[-1.0, 0.0], [1.0, 0.0]]
    np.testing.assert_allclose(actual, expected)

def test_transform_before_fit() -> None:
    test_array = np.array([[1.0, 10.0], [3.0, 10.0]])
    scaler = StandardScaler()
    with pytest.raises(ValueError):
        scaler.transform(test_array)

def test_transform_different_features() -> None:
    test_array_1 = np.array([[1.0, 10.0], [3.0, 10.0]])
    test_array_2 = np.array([[1.0], [3.0]])
    scaler = StandardScaler()
    scaler.fit(test_array_1)
    with pytest.raises(ValueError):
        scaler.transform(test_array_2)

def test_transform_new_data() -> None:
    X_train = np.array([[2.0, 4.0], [6.0, 8.0]])
    X_test = np.array([[8.0, 10.0]])
    scaler = StandardScaler()
    scaler.fit(X_train)
    actual = scaler.transform(X_test)
    expected = [[2.0, 2.0]]
    np.testing.assert_allclose(actual, expected)

def test_refit() -> None:
    fit_1 = np.array([[1.0], [3.0]])
    fit_2 = np.array([[10.0], [20.0]])
    test = np.array([[25.0]])
    scaler = StandardScaler()
    scaler.fit(fit_1)
    scaler.fit(fit_2)
    actual = scaler.transform(test)
    expected = [[2.0]]
    np.testing.assert_allclose(actual, expected)
    
def test_input_not_modified() -> None:
    test_array = np.array([[1.0, 10.0], [3.0, 10.0]])
    original = test_array.copy()
    scaler = StandardScaler()
    scaler.fit_transform(test_array)
    np.testing.assert_array_equal(test_array, original)
    
def test_fit_returns_self() -> None:
    test_array = np.array([[1.0, 10.0], [3.0, 10.0]])
    scaler = StandardScaler()
    result = scaler.fit(test_array)
    assert result is scaler

@pytest.mark.parametrize(
    "X",
    [
        np.array([1., 2.]),
        np.empty((0, 2)),
        np.array([[1., np.nan]]),
        np.array([[1., np.inf]]),
    ],
)
def test_fit_invalid_data(X: ArrayLike) -> None:
    scaler = StandardScaler()
    with pytest.raises(ValueError):
        scaler.fit(X)

@pytest.mark.parametrize(
    "X",
    [
        np.array([1., 2.]),
        np.empty((0, 2)),
        np.array([[1., np.nan]]),
        np.array([[1., np.inf]]),
    ],
)
def test_transform_invalid_data(X: ArrayLike) -> None:
    scaler = StandardScaler()
    scaler.fit(np.array([[1., 2.], [3., 4.]]))
    with pytest.raises(ValueError):
        scaler.transform(X)

def test_standard_scaler_accepts_list() -> None:
    X_train = [[1, 10], [3, 10]]
    X_test = [[5, 10]]
    scaler = StandardScaler()
    scaler.fit(X_train)
    actual = scaler.transform(X_test)
    expected = [[3.0, 0.0]]
    np.testing.assert_allclose(actual, expected)
    assert actual.dtype == np.float64

def test_failed_refit_preserves_state() -> None:
    scaler = StandardScaler()
    scaler.fit(np.array([[1.0], [5.0]]))
    with pytest.raises(ValueError):
        scaler.fit(np.array([[np.nan], [9.0]]))
    actual = scaler.transform(np.array([[3.0], [7.0]]))
    expected = [[0.0], [2.0]]
    np.testing.assert_allclose(actual, expected)