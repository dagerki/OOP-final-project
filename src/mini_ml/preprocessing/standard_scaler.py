import numpy as np
from numpy.typing import NDArray, ArrayLike
from typing import Self
from mini_ml.base import BaseTransformer
from mini_ml.utils.data_validation import DataValidator


class StandardScaler(BaseTransformer):
    def __init__(self) -> None:
        self._mean: NDArray[np.float64] | None = None
        self._scale: NDArray[np.float64] | None = None
        self._n_features: int | None = None 
        self._validator = DataValidator()

    def fit(self, X: ArrayLike,  y: NDArray[np.float64] | None = None) -> Self:
        X_checked = self._validator.check_array(X)
        self._mean = np.mean(X_checked, axis = 0)
        scale = np.std(X_checked, ddof = 0, axis = 0)
        scale[scale == 0] = 1
        self._scale = scale
        self._n_features = X_checked.shape[1]
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        if (self._mean is None) or (self._scale is None):
            raise ValueError("Cần gọi fit trước khi gọi transform.")
        X_checked = self._validator.check_array(X)
        if X_checked.shape[1] != self._n_features:
            raise ValueError("Số lượng đặc trưng không khớp với dữ liệu đã huấn luyện.")
        X_scale = (X_checked - self._mean) / self._scale
        return X_scale

