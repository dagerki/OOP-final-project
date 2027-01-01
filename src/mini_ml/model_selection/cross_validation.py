from collections.abc import Callable
from copy import deepcopy
from functools import partial

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_ml.base import BasePredictor
from mini_ml.metrics import accuracy_score
from mini_ml.model_selection.kfold import KFold
from mini_ml.pipeline import EstimatorStep, Pipeline
from mini_ml.utils.data_validation import DataValidator

Scorer = Callable[[NDArray[np.float64], NDArray[np.float64]], float]


def _clone_estimator[T: EstimatorStep](estimator: T) -> T:
    """Khởi tạo lại mô hình từ các tham số ban đầu, bỏ phần đã học."""
    params = estimator.get_params(deep=False)
    if isinstance(estimator, Pipeline):
        # Mỗi bước cũng cần được fit lại, kể cả khi pipeline đã học từ trước.
        params["steps"] = [
            (name, _clone_estimator(step)) for name, step in estimator.steps
        ]
    else:
        params = deepcopy(params)

    return type(estimator)(**params)


def cross_val_score(
    estimator: BasePredictor,
    X: ArrayLike,
    y: ArrayLike,
    *,
    cv: KFold | int = 5,
    scoring: Scorer,
) -> NDArray[np.float64]:
    """Huấn luyện và đánh giá một mô hình mới ở mỗi fold.

    Args:
        estimator: Mô hình hoặc Pipeline cần đánh giá.
        X: Dữ liệu đầu vào, mỗi hàng ứng với một mẫu.
        y: Nhãn hoặc giá trị thực tế của các mẫu.
        cv: Số fold hoặc đối tượng KFold đã thiết lập.
        scoring: Hàm tính điểm nhận lần lượt giá trị dự đoán và giá trị thực tế.

    Returns:
        Mảng điểm theo thứ tự các fold. Nếu dùng MSE thì điểm càng nhỏ càng tốt.
    """
    if not callable(scoring):
        raise TypeError("scoring phải là hàm tính điểm.")

    validator = DataValidator()
    X_checked = validator.check_array(X)
    y_checked = validator.check_y(y, multi_output=True)
    if y_checked.ndim == 2 and y_checked.shape[1] == 1:
        y_checked = y_checked.ravel()

    if scoring is accuracy_score and y_checked.ndim == 1:
        scoring = partial(accuracy_score, multi_label=False)

    splitter = cv if isinstance(cv, KFold) else KFold(n_splits=cv)
    scores = []

    for train_idx, val_idx in splitter.split(X_checked, y_checked):
        model = _clone_estimator(estimator)
        model.fit(X_checked[train_idx], y_checked[train_idx])

        y_pred = model.predict(X_checked[val_idx])
        y_true = y_checked[val_idx]
        if y_pred.shape != y_true.shape:
            raise ValueError("Kích thước dự đoán không khớp với dữ liệu thực tế.")

        scores.append(scoring(y_pred, y_true))

    return np.asarray(scores, dtype=np.float64)
