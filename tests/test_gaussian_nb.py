import numpy as np
import pytest

from mini_ml.models.gaussian_nb import _compute_class_stats


def test_class_stats() -> None:
    # Hai cột lần lượt là số giờ học và điểm giữa kỳ.
    X = np.array([[3., 6.], [1., 3.], [4., 8.], [1., 5.], [5., 10.]])
    y = np.array([1, 0, 1, 0, 1])

    classes, priors, means, variances = _compute_class_stats(X, y)

    np.testing.assert_array_equal(classes, [0, 1])
    np.testing.assert_allclose(priors, [2 / 5, 3 / 5])
    np.testing.assert_allclose(means, [[1., 4.], [4., 8.]])
    np.testing.assert_allclose(variances, [[0., 1.], [2 / 3, 8 / 3]])


def test_single_sample_in_class() -> None:
    # Nhãn không nhất thiết bắt đầu từ 0 hay liên tiếp nhau.
    X = [[10.], [2.], [6.]]
    y = [7, 2, 2]

    classes, priors, means, variances = _compute_class_stats(X, y)

    np.testing.assert_array_equal(classes, [2, 7])
    np.testing.assert_allclose(priors, [2 / 3, 1 / 3])
    np.testing.assert_allclose(means, [[4.], [10.]])
    np.testing.assert_allclose(variances, [[4.], [0.]])


def test_inconsistent_samples() -> None:
    with pytest.raises(ValueError, match="cùng số mẫu"):
        _compute_class_stats([[1.], [2.]], [0])


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_invalid_feature(value: float) -> None:
    with pytest.raises(ValueError):
        _compute_class_stats([[1.], [value]], [0, 1])
