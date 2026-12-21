from typing import Self
import numpy as np
from numpy.typing import NDArray
import pytest

from mini_ml.pipeline import Pipeline
from mini_ml.models.linear_regression import LinearRegression
from mini_ml.preprocessing.standard_scaler import StandardScaler

class FakeScaleTransformer:
    def __init__(self, factor: float = 2.0) -> None:
        self.factor = factor
        self.fit_count = 0

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        self.fit_count += 1
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return X * self.factor

    def get_params(self, deep: bool = True) -> dict[str, object]:
        return {"factor": self.factor}

    def set_params(self, **params: object) -> Self:
        for key, value in params.items():
            if key != "factor":
                raise ValueError(f"Không tồn tại tham số {key} trong models")
            if isinstance(value, (int, float)):
                self.factor = float(value)
            else:
                raise TypeError("Tham số factor phải là số thực")

@pytest.fixture
def regression_data() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    X_train = np.array([[1.0], [2.0], [3.0], [4.0]])
    Y_train = np.array([3.0, 5.0, 7.0, 9.0])
    return (X_train, Y_train)

def test_pipeline_fit_and_predict(regression_data):
    X_train, Y_train = regression_data
    pipeline = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
    pipeline.fit(X_train, Y_train)
    X_test = np.array([[3.0], [4.0], [5.0]])
    predict = pipeline.predict(X_test)
    np.testing.assert_allclose(predict, np.array([7.0, 9.0, 11.0]))

def test_pipeline_protocol_with_fake_transformer(regression_data):
    X_train, Y_train = regression_data
    fake = FakeScaleTransformer(3.0)
    pipeline = Pipeline([("fake", fake), ('lr', LinearRegression())])
    pipeline.fit(X_train, Y_train)
    X_test = np.array([[5.0]])
    predict = pipeline.predict(X_test)
    np.testing.assert_allclose(predict, np.array([11]))
    assert fake.fit_count == 1
