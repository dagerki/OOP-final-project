import numpy as np

from mini_ml.models.kmeans import _assign_labels, _squared_distances


def test_squared_distances() -> None:
    X = np.array([
        [1., 2., 3.],
        [4., 5., 6.],
        [7., 8., 9.],
        [2., 3., 4.],
    ])
    centers = np.array([[1., 1., 1.], [5., 5., 5.]])
    expected = np.array([
        [5., 29.],
        [50., 2.],
        [149., 29.],
        [14., 14.],
    ])

    actual = _squared_distances(X, centers)
    np.testing.assert_allclose(actual, expected)

def test_assign_labels() -> None:
    distances = np.array([
        [3., 1., 7.],
        [2., 5., 6.],
        [8., 3., 1.],
        [4., 2., 9.],
    ])
    expected = np.array([1, 0, 2, 1], dtype=np.intp)
    actual = _assign_labels(distances)
    np.testing.assert_array_equal(actual, expected)

def test_assign_labels_tie() -> None:
    distances = np.array([[9., 2., 2.]])
    expected = np.array([1], dtype=np.intp)
    actual = _assign_labels(distances)
    np.testing.assert_array_equal(actual, expected)

def test_zero_distance() -> None:
    X = np.array([[2., -1.]])
    centers = np.array([[0., 0.], [2., -1.]])
    expected = np.array([[5., 0.]])
    actual = _squared_distances(X, centers)
    np.testing.assert_allclose(actual, expected)

