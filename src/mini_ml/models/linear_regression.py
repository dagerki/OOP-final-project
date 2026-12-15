from mini_ml.base import BasePredictor
from typing import Self
import numpy as np
from numpy.typing import NDArray

class LinearRegression(BasePredictor):
    def __init__(self) -> None:
        super().__init__()
        self._coef: NDArray[np.float64] | None = None
        self._intercept: float | None = None

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        if y is None:
            raise ValueError("LinearRegression cần y để huấn luyện.")

        if X.ndim != 2:
            raise ValueError("X phải là mảng hai chiều.")

        if y.ndim != 1 or len(y) != X.shape[0]:
            raise ValueError("y phải là mảng một chiều, có số mẫu bằng X.")

        m, n = X.shape

        if m == 0 or n == 0:
            raise ValueError("X không được rỗng.")

        X_b = np.c_[np.ones((m, 1)), X]
        theta = np.linalg.lstsq(X_b, y, rcond=None)[0]

        self._intercept = float(theta[0])
        self._coef = theta[1:]
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._coef is None or self._intercept is None:
            raise ValueError("Cần gọi fit() trước predict().")

        if X.ndim != 2:
            raise ValueError("X phải là mảng hai chiều.")

        if X.shape[1] != self._coef.shape[0]:
            raise ValueError("Số đặc trưng phải khớp với dữ liệu huấn luyện.")

        return X @ self._coef + self._intercept