from mini_ml.base import BasePredictor
from typing import Self
import numpy as np
from numpy.typing import NDArray
from mini_ml.exceptions import NotFittedError
from mini_ml.utils.data_validation import DataValidator
from mini_ml.utils.persistence import JsonPersistenceMixin

class LinearRegression(BasePredictor, JsonPersistenceMixin):
    """Mô hình hồi quy tuyến tính tìm nghiệm bằng phương pháp bình phương tối thiểu."""

    def __init__(self) -> None:
        super().__init__()
        self._coef: NDArray[np.float64] | None = None
        self._intercept: float | None = None
        self._validator = DataValidator()

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        """Học các tham số từ dữ liệu huấn luyện.
        
        Args:
            X: Mảng dữ liệu đặc trưng đầu vào, kích thước (n_samples, n_features).
            y: Mảng giá trị mục tiêu số thực cần dự đoán (bắt buộc).
        
        Returns:
            Chính mô hình dự đoán sau khi huấn luyện.
        """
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
        """Dự đoán kết quả đầu ra cho dữ liệu mới dựa trên mô hình đã học.
        
        Args:
            X: Mảng dữ liệu đặc trưng cần dự đoán, kích thước (n_samples, n_features).
        
        Returns:
            Mảng chứa giá trị dự đoán tương ứng với từng mẫu.

        Raises:
            ValueError: Nếu chưa gọi fit trước đó hoặc dữ liệu đầu vào không hợp lệ.
        """
        if self._coef is None or self._intercept is None:
            raise NotFittedError('Chưa gọi fit trước khi dự đoán')

        X_checked = self._validator.check_array(X)

        if X_checked.shape[1] != self._coef.shape[0]:
            raise ValueError("Số đặc trưng phải khớp với dữ liệu huấn luyện.")

        return X_checked @ self._coef + self._intercept