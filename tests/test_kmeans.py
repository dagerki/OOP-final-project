import numpy as np

from mini_ml.models.kmeans import _assign_labels, _compute_inertia, _squared_distances, _update_centers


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

def test_update_centers() -> None:
    X = np.array([
        [2., 4.],
        [8., 10.],
        [4., 6.],
        [11., 12.],
        [6., 8.],
    ])
    labels = np.array([0, 1, 0, 1, 0], dtype=np.intp)
    centers = np.array([[2., 4.], [8., 10.]])
    expected = np.array([[4., 6.], [9.5, 11.]])
    actual = _update_centers(X, labels, centers)
    np.testing.assert_allclose(actual, expected)

def test_update_centers_keeps_empty_cluster() -> None:
    X = np.array([[1., 2.], [3., 4.], [9., 8.]])
    labels = np.array([0, 0, 1], dtype=np.intp)
    centers = np.array([[1., 2.], [8., 8.], [20., 20.]])
    expected = np.array([[2., 3.], [9., 8.], [20., 20.]])
    actual = _update_centers(X, labels, centers)
    np.testing.assert_allclose(actual, expected)

def test_update_centers_does_not_modify_inputs() -> None:
    X = np.array([[1., 2.], [3., 4.], [9., 8.]])
    labels = np.array([0, 0, 1], dtype=np.intp)
    centers = np.array([[1., 2.], [8., 8.]])
    original_X = X.copy()
    original_labels = labels.copy()
    original_centers = centers.copy()
    _update_centers(X, labels, centers)
    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(labels, original_labels)
    np.testing.assert_array_equal(centers, original_centers)

def test_compute_inertia() -> None:
    squared_distances = np.array([[1., 9.], [16., 4.], [9., 25.]])
    labels = np.array([0, 1, 0], dtype=np.intp)
    expected = 1. + 4. + 9.
    actual = _compute_inertia(squared_distances, labels)
    np.testing.assert_allclose(actual, expected)

def test_compute_inertia_uses_given_labels() -> None:
    squared_distances = np.array([[0.25, 2.25], [1., 9.]])
    labels = np.array([1, 0], dtype=np.intp)
    expected = 2.25 + 1.
    actual = _compute_inertia(squared_distances, labels)
    np.testing.assert_allclose(actual, expected)

def test_compute_inertia_zero() -> None:
    squared_distances = np.array([[0., 5.], [5., 0.]])
    labels = np.array([0, 1], dtype=np.intp)
    actual = _compute_inertia(squared_distances, labels)
    np.testing.assert_allclose(actual, 0.)
