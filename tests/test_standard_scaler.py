import numpy as np
from mini_ml.standard_scaler import StandardScaler
import pytest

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

