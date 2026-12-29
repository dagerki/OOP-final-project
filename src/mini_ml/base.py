from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy.typing import NDArray

from inspect import signature

class BaseEstimator(ABC):
    """Lớp cơ sở trừu tượng cho mọi mô hình và bộ biến đổi trong thư viện.

    Cung cấp giao diện huấn luyện chung cùng cơ chế truy xuất và cập nhật
    siêu tham số tự động dựa trên chữ ký hàm khởi tạo.
    """
        

    @abstractmethod
    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        """Học các tham số từ dữ liệu huấn luyện.

        Args:
            X: Mảng dữ liệu đặc trưng đầu vào, kích thước (n_samples, n_features).
            y: Mảng nhãn hoặc giá trị mục tiêu tương ứng, hoặc None với bài toán
                không giám sát.

        Returns:
            Chính đối tượng ước lượng sau khi huấn luyện.
        """
        pass

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Lấy danh sách siêu tham số hiện tại của đối tượng.

        Args:
            deep: Nếu là True, lấy thêm cả siêu tham số của các đối tượng ước lượng
                con bên trong dưới dạng ``tên_con__tham_số``.

        Returns:
            Từ điển ánh xạ tên siêu tham số sang giá trị hiện tại của chúng.
        """
        params: dict[str, object] = {}

        parameters = signature(type(self).__init__).parameters

        for name in parameters:
            if name == "self":
                continue

            value = getattr(self, name)
            params[name] = value

            if deep and isinstance(value, BaseEstimator):
                for sub_name, sub_value in value.get_params().items():
                    params[f"{name}__{sub_name}"] = sub_value

        return params

    def set_params(self, **params: object) -> Self:
        """Cập nhật giá trị cho các siêu tham số của đối tượng.

        Args:
            **params: Các cặp tên và giá trị siêu tham số cần thiết lập.

        Returns:
            Chính đối tượng ước lượng sau khi cập nhật tham số.

        Raises:
            ValueError: Nếu có tên tham số không tồn tại trong hàm khởi tạo.
        """
        valid_params = self.get_params(deep=False)

        for name in params:
            if name not in valid_params:
                raise ValueError(f"Tham số không hợp lệ: {name}")

        for name, value in params.items():
            setattr(self, name, value)

        return self

class BasePredictor(BaseEstimator, ABC):
    """Lớp cơ sở trừu tượng cho các mô hình thực hiện dự đoán hoặc phân cụm."""
    @abstractmethod
    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Dự đoán kết quả đầu ra cho dữ liệu mới dựa trên mô hình đã học.

        Args:
            X: Mảng dữ liệu đặc trưng cần dự đoán, kích thước (n_samples, n_features).

        Returns:
            Mảng chứa giá trị dự đoán hoặc nhãn cụm tương ứng với từng mẫu.
        """
        pass

class BaseTransformer(BaseEstimator, ABC):
    """Lớp cơ sở trừu tượng cho các bộ tiền xử lý và biến đổi dữ liệu."""
    @abstractmethod
    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Biến đổi dữ liệu đầu vào dựa trên các thông số đã học từ fit.

        Args:
            X: Mảng dữ liệu cần biến đổi, kích thước (n_samples, n_features).

        Returns:
            Mảng dữ liệu mới sau khi đã áp dụng phép biến đổi.
        """
        pass

    def fit_transform(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
        """Học thông số từ dữ liệu rồi áp dụng biến đổi ngay trên dữ liệu đó.

        Args:
            X: Mảng dữ liệu đặc trưng đầu vào, kích thước (n_samples, n_features).
            y: Mảng nhãn mục tiêu tùy chọn, mặc định là None.

        Returns:
            Mảng dữ liệu sau khi đã huấn luyện và biến đổi.
        """
        self.fit(X, y)
        return self.transform(X)