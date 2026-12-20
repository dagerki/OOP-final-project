from mini_ml.base import BasePredictor
from typing import Self
import numpy as np
from numpy.typing import NDArray
from mini_ml.utils.data_validation import DataValidator

class LinearRegression(BasePredictor):
    def __init__(self) -> None:
        super().__init__()
        self._coef: NDArray[np.float64] | None = None
        self._intercept: float | None = None
        self._validator = DataValidator()

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        result = self._validator.validate_data(X, y, y_numeric=True, allow_none_y=False)

        if not isinstance(result, tuple):
            raise TypeError("Expected validated X and y.")

        X_checked, y_checked = result
        
        m, n = X_checked.shape

        if m == 0 or n == 0:
            raise ValueError("X không được rỗng.")

        X_b = np.c_[np.ones((m, 1)), X_checked]
        theta = np.linalg.lstsq(X_b, y_checked, rcond=None)[0]

        self._intercept = float(theta[0])
        self._coef = theta[1:]
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._coef is None or self._intercept is None:
            raise ValueError("Cần gọi fit() trước predict().")

        X_checked = self._validator.check_array(X)

        if X_checked.shape[1] != self._coef.shape[0]:
            raise ValueError("Số đặc trưng phải khớp với dữ liệu huấn luyện.")

        return X_checked @ self._coef + self._intercept