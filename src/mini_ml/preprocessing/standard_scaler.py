import numpy as np
from numpy.typing import NDArray, ArrayLike
from typing import Self
from mini_ml.exceptions import NotFittedError
from mini_ml.base import BaseTransformer
from mini_ml.utils.data_validation import DataValidator
from mini_ml.utils.persistence import JsonPersistenceMixin

class StandardScaler(BaseTransformer, JsonPersistenceMixin):
    """Chuẩn hóa từng cột dựa trên trung bình và độ lệch chuẩn của tập huấn luyện.

    Khi chuẩn hóa dữ liệu mới, dùng lại các giá trị đã tính ở lần fit gần nhất.
    """

    def __init__(self) -> None:
        self._mean: NDArray[np.float64] | None = None
        self._scale: NDArray[np.float64] | None = None
        self._n_features: int | None = None 
        self._validator = DataValidator()

    def fit(self, X: ArrayLike,  y: NDArray[np.float64] | None = None) -> Self:
        """Tính và lưu trung bình, độ lệch chuẩn của từng cột.

        Với cột có độ lệch chuẩn bằng 0, dùng 1 làm mẫu số để tránh chia cho 0.

        Args:
            X: Dữ liệu huấn luyện, mỗi hàng là một mẫu, mỗi cột là một đặc trưng.
            y: Giữ cho thống nhất với các mô hình khác. Hàm này không dùng đến y.

        Returns:
            Chính đối tượng StandardScaler sau khi fit.

        Raises:
            ValueError: Nếu X rỗng, không phải mảng hai chiều, chứa số phức,
                NaN, giá trị vô cực hoặc chuỗi không đổi được sang số.
        """
        X_checked = self._validator.check_array(X)
        self._mean = np.mean(X_checked, axis = 0)
        scale = np.std(X_checked, ddof = 0, axis = 0)
        scale[scale == 0] = 1
        self._scale = scale
        self._n_features = X_checked.shape[1]
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Trừ từng cột cho trung bình rồi chia cho hệ số đã lưu khi fit.

        Args:
            X: Dữ liệu cần chuẩn hóa. Số hàng có thể thay đổi, nhưng số cột
                và thứ tự các đặc trưng phải giữ nguyên như lúc fit.

        Returns:
            Mảng đã chuẩn hóa, có cùng kích thước với X.

        Raises:
            ValueError: Nếu chưa gọi fit, dữ liệu không hợp lệ hoặc số cột
                khác với lúc fit.
        """
        if (self._mean is None) or (self._scale is None):
            raise NotFittedError("Cần gọi fit trước khi gọi transform.")
        X_checked = self._validator.check_array(X)
        if X_checked.shape[1] != self._n_features:
            raise ValueError("Số lượng đặc trưng không khớp với dữ liệu đã huấn luyện.")
        X_scale = (X_checked - self._mean) / self._scale
        return X_scale

