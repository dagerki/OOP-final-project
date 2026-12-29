"""Kiểm thử khởi tạo tâm cụm và một lần chạy K-Means."""

import numpy as np
import pytest

from mini_ml.models import kmeans


def test_init_centers_distinct_rows() -> None:
    X = np.array([[1., 2.], [1., 2.], [1., 2.], [8., 9.]])
    original = X.copy()

    centers = kmeans._init_centers(X, 2, np.random.default_rng(1))

    assert centers.shape == (2, 2)
    # Hai tâm có thể xuất hiện theo bất kỳ thứ tự nào.
    np.testing.assert_array_equal(np.unique(centers, axis=0), [[1., 2.], [8., 9.]])
    np.testing.assert_array_equal(X, original)


def test_init_centers_same_seed() -> None:
    X = np.array([[0., 1.], [2., 3.], [4., 5.], [6., 7.]])

    first = kmeans._init_centers(X, 2, np.random.default_rng(42))
    second = kmeans._init_centers(X, 2, np.random.default_rng(42))

    assert first.shape == (2, 2)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("n_clusters", [-1, 0, 3])
def test_init_centers_invalid_count(n_clusters: int) -> None:
    # Có ba hàng nhưng chỉ có hai điểm phân biệt.
    X = np.array([[1.], [1.], [5.]])
    with pytest.raises(ValueError):
        kmeans._init_centers(X, n_clusters, np.random.default_rng(42))


def test_run_once_two_features() -> None:
    X = np.array([[0., 0.], [2., 2.], [8., 8.], [10., 10.]])
    initial = np.array([[0., 0.], [10., 10.]])
    original_X = X.copy()
    original_centers = initial.copy()

    centers, labels, inertia = kmeans._run_once(X, initial, max_iter=10, tol=0.0)

    np.testing.assert_allclose(centers, [[1., 1.], [9., 9.]])
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    assert inertia == pytest.approx(8.0)
    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(initial, original_centers)


def test_run_once_multiple_updates() -> None:
    X = np.array([[0.], [2.], [3.], [10.]])
    initial = np.array([[0.], [3.]])

    centers, labels, inertia = kmeans._run_once(X, initial, max_iter=10, tol=0.0)

    np.testing.assert_allclose(centers, [[5. / 3.], [10.]])
    np.testing.assert_array_equal(labels, [0, 0, 0, 1])
    assert inertia == pytest.approx(14. / 3.)


@pytest.mark.parametrize(
    ("max_iter", "tol"),
    [(1, 0.0), (10, 2.0)],
    ids=["max_iter", "tol"],
)
def test_run_once_final_labels(max_iter: int, tol: float) -> None:
    X = np.array([[0.], [2.], [3.], [10.]])
    initial = np.array([[0.], [3.]])

    centers, labels, inertia = kmeans._run_once(X, initial, max_iter=max_iter, tol=tol)

    # Sau một vòng, tâm thứ hai đi từ 3 đến 5. Điểm 2 đổi sang cụm 0.
    np.testing.assert_allclose(centers, [[0.], [5.]])
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    assert inertia == pytest.approx(33.0)  # 0 + 4 + 4 + 25


@pytest.mark.parametrize(("max_iter", "tol"), [(0, 0.0), (10, -0.1)])
def test_run_once_invalid_parameters(max_iter: int, tol: float) -> None:
    X = np.array([[0.], [1.], [5.]])
    initial = np.array([[0.], [5.]])

    with pytest.raises(ValueError):
        kmeans._run_once(X, initial, max_iter=max_iter, tol=tol)
