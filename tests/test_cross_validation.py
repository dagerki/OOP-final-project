from typing import Self

import numpy as np
import pytest
from numpy.typing import NDArray

from mini_ml.base import BasePredictor
from mini_ml.metrics import MSE, accuracy_score
from mini_ml.model_selection.cross_validation import cross_val_score
from mini_ml.model_selection.kfold import KFold
from mini_ml.models.linear_regression import LinearRegression
from mini_ml.pipeline import Pipeline
from mini_ml.preprocessing.standard_scaler import StandardScaler


class FakePredictor(BasePredictor):
    """Dùng cột đầu để dự đoán. Mỗi lần fit sẽ cộng thêm một lần độ lệch."""

    def __init__(self, offset: float = 0.0) -> None:
        self.offset = offset
        self.fit_count = 0

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        self.fit_count += 1
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return X[:, 0] + self.offset * self.fit_count


@pytest.fixture
def data() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return np.arange(4.0).reshape(-1, 1), np.array([0.0, 1.0, 2.0, 7.0])


def test_mse_per_fold(data) -> None:
    X, y = data
    scores = cross_val_score(LinearRegression(), X, y, cv=2, scoring=MSE)

    # Fold 1 dự đoán [-8, -3], fold 2 dự đoán [2, 3].
    np.testing.assert_allclose(scores, [40.0, 8.0])
    assert scores.dtype == np.float64


def test_order_of_metric_arguments(data) -> None:
    X, y = data

    def mean_error(y_pred, y_true):
        return float(np.mean(y_pred - y_true))

    scores = cross_val_score(LinearRegression(), X, y, cv=2, scoring=mean_error)
    np.testing.assert_allclose(scores, [-6.0, -2.0])


def test_accuracy_with_1d_labels() -> None:
    X = [[0], [1], [0], [1], [1], [1]]
    y = [0, 1, 1, 1, 0, 0]
    scores = cross_val_score(FakePredictor(), X, y, cv=KFold(3), scoring=accuracy_score)
    np.testing.assert_allclose(scores, [1.0, 0.5, 0.0])


def test_new_model_for_each_fold(data) -> None:
    X, y = data
    model = FakePredictor(offset=2.0).fit(X, y)
    scores = cross_val_score(model, X, X[:, 0] + 2, cv=2, scoring=MSE)

    np.testing.assert_allclose(scores, [0.0, 0.0])
    assert model.fit_count == 1


def test_pipeline_fits_only_on_train(data) -> None:
    X, y = data
    scaler = StandardScaler()
    model = FakePredictor(offset=1.0)
    pipe = Pipeline([("scale", scaler), ("model", model)]).fit(X, y)
    before = pipe.predict(X).copy()

    # Mỗi fold có trung bình và độ lệch chuẩn riêng.
    # Sau chuẩn hóa, hai tập validation lần lượt là [-5, -3] và [3, 5].
    scores = cross_val_score(pipe, X, [-4, -2, 4, 6], cv=2, scoring=MSE)

    np.testing.assert_allclose(scores, [0.0, 0.0])
    np.testing.assert_array_equal(pipe.predict(X), before)
    assert model.fit_count == 1


def test_pipeline_with_linear_regression(data) -> None:
    X, y = data
    pipe = Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())])
    scores = cross_val_score(pipe, X, y[:, None], cv=2, scoring=MSE)

    np.testing.assert_allclose(scores, [40.0, 8.0])
    with pytest.raises(ValueError):
        pipe.predict(X)


def test_default_folds() -> None:
    X = np.arange(10.0).reshape(-1, 1)
    scores = cross_val_score(FakePredictor(), X, X[:, 0], scoring=MSE)
    np.testing.assert_array_equal(scores, np.zeros(5))


def test_shuffled_uneven_folds() -> None:
    X = np.arange(7.0).reshape(-1, 1)
    y = X[:, 0] ** 2
    cv = KFold(3, shuffle=True, random_state=42)
    original_X, original_y = X.copy(), y.copy()

    scores = cross_val_score(FakePredictor(), X, y, cv=cv, scoring=MSE)
    expected = [MSE(X[val, 0], y[val]) for _, val in cv.split(X)]
    np.testing.assert_allclose(scores, expected)
    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(y, original_y)


@pytest.mark.parametrize("cv", [1, 5])
def test_invalid_fold_count(data, cv) -> None:
    X, y = data
    with pytest.raises(ValueError):
        cross_val_score(LinearRegression(), X, y, cv=cv, scoring=MSE)


def test_invalid_scoring(data) -> None:
    X, y = data
    with pytest.raises(TypeError, match="scoring"):
        cross_val_score(LinearRegression(), X, y, cv=2, scoring="MSE")


def test_inconsistent_samples(data) -> None:
    X, y = data
    with pytest.raises(ValueError):
        cross_val_score(LinearRegression(), X, y[:-1], cv=2, scoring=MSE)


def test_inconsistent_prediction_shape(data) -> None:
    X, y = data
    with pytest.raises(ValueError, match="Kích thước"):
        cross_val_score(FakePredictor(), X, np.column_stack((y, y)), cv=2, scoring=MSE)


@pytest.mark.parametrize(
    ("X", "y"),
    [
        ([], []),
        (np.empty((0, 2)), []),
        ([[1], [2], [3]], None),
        ([1, 2, 3], [0, 1, 1]),
        ([[1], [np.nan], [3]], [0, 1, 1]),
        ([[1], [np.inf], [3]], [0, 1, 1]),
        ([[1], [2], [3]], [0, None, 1]),
        ([[1], [2], [3]], [0, 1, np.nan]),
        ([[1], [2], [3]], ["đậu", 1, 0]),
    ],
)
def test_invalid_data_before_fit(X, y) -> None:
    with pytest.raises(ValueError):
        cross_val_score(FakePredictor(), X, y, cv=2, scoring=MSE)
