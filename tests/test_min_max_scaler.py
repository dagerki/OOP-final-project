import numpy as np
import pytest

from mini_ml.preprocessing.min_max_scaler import MinMaxScaler


def test_custom_range_and_inverse() -> None:
    X = np.array([[1., 5.], [3., 5.], [5., 5.]])
    original = X.copy()
    scaler = MinMaxScaler((-1, 1))
    scaled = scaler.fit_transform(X)
    np.testing.assert_allclose(scaled, [[-1, -1], [0, -1], [1, -1]])
    np.testing.assert_allclose(scaler.inverse_transform(scaled), original)
    np.testing.assert_array_equal(X, original)

def test_new_data_and_clipping() -> None:
    scaler = MinMaxScaler().fit([[2], [6]])
    np.testing.assert_allclose(scaler.transform([[0], [8]]), [[-0.5], [1.5]])
    scaler = MinMaxScaler(clip=True).fit([[2], [6]])
    np.testing.assert_allclose(scaler.transform([[0], [8]]), [[0], [1]])

def test_in_place_with_nan() -> None:
    X = np.array([[2.], [np.nan], [6.]])
    scaler = MinMaxScaler(copy=False)
    assert scaler.fit_transform(X) is X
    np.testing.assert_allclose(X, [[0], [np.nan], [1]])
    assert scaler.inverse_transform(X) is X
    np.testing.assert_allclose(X, [[2], [np.nan], [6]])

def test_invalid_range(bounds: tuple[float, float]) -> None:
    with pytest.raises(ValueError):
        MinMaxScaler(bounds)

def test_transform_requires_fit_and_matching_features() -> None:
    scaler = MinMaxScaler()
    for transform in (scaler.transform, scaler.inverse_transform):
        with pytest.raises(ValueError, match="fit"):
            transform([[1]])
    scaler.fit([[1, 2]])
    for transform in (scaler.transform, scaler.inverse_transform):
        with pytest.raises(ValueError, match="features"):
            transform([[1]])


