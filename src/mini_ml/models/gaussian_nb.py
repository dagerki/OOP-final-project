import numpy as np
from numpy.typing import ArrayLike

from mini_ml.utils.data_validation import DataValidator, FloatArray, LabelArray


def _compute_class_stats(
    X: ArrayLike, y: ArrayLike
) -> tuple[LabelArray, FloatArray, FloatArray, FloatArray]:
    """Tính tỉ lệ mẫu, trung bình và phương sai của từng lớp.

    Args:
        X: Mỗi hàng là một mẫu, mỗi cột là một đặc trưng.
        y: Nhãn tương ứng với từng hàng của X.

    Returns:
        Các nhãn, tỉ lệ mẫu của từng lớp, trung bình và phương sai.
        Hàng i của hai ma trận cuối ứng với lớp classes[i].
    """
    validator = DataValidator()
    X_checked = validator.check_array(X)
    y_checked = validator.check_y(y)

    if X_checked.shape[0] != y_checked.shape[0]:
        raise ValueError("X và y phải có cùng số mẫu.")

    classes, counts = np.unique(y_checked, return_counts=True)
    priors = counts / X_checked.shape[0]
    means = np.empty((len(classes), X_checked.shape[1]), dtype=np.float64)
    variances = np.empty_like(means)

    for i, label in enumerate(classes):
        X_class = X_checked[y_checked == label]
        means[i] = np.mean(X_class, axis=0)
        variances[i] = np.var(X_class, axis=0, ddof=0)

    return classes, priors, means, variances
