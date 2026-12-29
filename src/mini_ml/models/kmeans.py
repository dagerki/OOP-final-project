from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_ml.base import BasePredictor
from mini_ml.utils.data_validation import DataValidator


def _squared_distances(X: NDArray[np.float64], centers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Tính bình phương khoảng cách Euclid từ mỗi điểm đến từng tâm cụm.

    Args:
        X: Mảng dữ liệu, mỗi hàng là một điểm.
        centers: Tọa độ các tâm cụm, mỗi hàng là một tâm.

    Returns:
        Ma trận có số hàng bằng số điểm và số cột bằng số cụm.
        Phần tử [i, j] là bình phương khoảng cách từ điểm i đến tâm j.
    """
    new_X = X[:, np.newaxis, :]
    new_centers = centers[np.newaxis, :, :]
    diff = new_X - new_centers
    square = diff ** 2
    squared_distances: NDArray[np.float64] = np.sum(square, axis=-1)
    return squared_distances

def _assign_labels(squared_distances: NDArray[np.float64]) -> NDArray[np.intp]:
    """Gán mỗi điểm vào cụm có tâm gần nhất.

    Args:
        squared_distances: Bình phương khoảng cách từ mỗi điểm đến các tâm.

    Returns:
        Mảng nhãn theo thứ tự các điểm. Nếu có nhiều tâm cùng gần nhất,
        chọn tâm có chỉ số nhỏ nhất.
    """
    labels: NDArray[np.intp] = np.argmin(squared_distances, axis=1)
    return labels

def _update_centers(X: NDArray[np.float64], labels: NDArray[np.intp], centers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Tính lại tâm từng cụm bằng cách lấy trung bình tọa độ các điểm trong cụm.

    Args:
        X: Mảng dữ liệu, mỗi hàng là một điểm.
        labels: Nhãn cụm của từng điểm trong X.
        centers: Tọa độ các tâm trước khi cập nhật.

    Returns:
        Mảng tâm mới. Cụm nào không có điểm thì giữ nguyên tâm cũ.
    """
    new_centers = centers.copy()
    n = np.shape(centers)[0]
    for i in range(n):
        mask = labels == i
        cluster_points = X[mask]
        if np.shape(cluster_points)[0]:
            new_center = np.mean(cluster_points, axis = 0)
            new_centers[i] = new_center
    return new_centers

def _compute_inertia(squared_distances: NDArray[np.float64], labels: NDArray[np.intp]) -> float:
    """Tính tổng bình phương khoảng cách từ mỗi điểm đến tâm cụm đã gán.

    Args:
        squared_distances: Bình phương khoảng cách từ mỗi điểm đến các tâm.
        labels: Nhãn cụm đã gán cho từng điểm.

    Returns:
        Giá trị hàm mục tiêu J. Mỗi điểm i chỉ đóng góp giá trị ở cột
        labels[i] trên hàng i.
    """
    rows = np.arange(np.shape(labels)[0])
    values = squared_distances[rows, labels]
    return float(sum(values))


def _init_centers(
    X: NDArray[np.float64], n_clusters: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Chọn ngẫu nhiên các tâm ban đầu sao cho không trùng tọa độ."""
    unique_X = np.unique(X, axis=0)
    n_unique = unique_X.shape[0]
    if not 1 <= n_clusters <= n_unique:
        raise ValueError("Số cụm phải nằm trong khoảng từ 1 đến số điểm phân biệt.")
    choices = rng.choice(n_unique, size=n_clusters, replace=False)
    centers: NDArray[np.float64] = unique_X[choices]
    return centers


def _run_once(
    X: NDArray[np.float64],
    initial_centers: NDArray[np.float64],
    max_iter: int,
    tol: float,
) -> tuple[NDArray[np.float64], NDArray[np.intp], float]:
    """Chạy K-Means từ một bộ tâm ban đầu, trả về tâm, nhãn và J."""
    if max_iter < 1 or not np.isfinite(tol) or tol < 0:
        raise ValueError("max_iter phải dương và tol phải hữu hạn, không âm.")

    centers = initial_centers.copy()
    for _ in range(max_iter):
        labels = _assign_labels(_squared_distances(X, centers))
        new_centers = _update_centers(X, labels, centers)
        shifts = np.linalg.norm(new_centers - centers, axis=1)
        centers = new_centers
        if np.max(shifts) <= tol:
            break

    # Tâm vừa dịch chuyển nên có điểm có thể đổi cụm ngay ở vòng cuối.
    distances = _squared_distances(X, centers)
    labels = _assign_labels(distances)
    return centers, labels, _compute_inertia(distances, labels)


class KMeans(BasePredictor):
    """Chọn lần phân cụm có tổng bình phương khoảng cách đến tâm nhỏ nhất.

    Args:
        n_clusters: Số cụm cần tìm.
        max_iter: Số lần cập nhật tâm tối đa trong mỗi lần chạy.
        random_state: Seed để có thể lặp lại kết quả khi giữ nguyên dữ liệu.
        n_init: Số lần chọn bộ tâm ban đầu.
        tol: Dừng khi mọi tâm dịch chuyển không quá ngưỡng này.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        max_iter: int = 300,
        random_state: int | None = None,
        *,
        n_init: int = 10,
        tol: float = 1e-4,
    ) -> None:
        super().__init__()
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.n_init = n_init
        self.tol = tol
        self._centers: NDArray[np.float64] | None = None
        self._labels: NDArray[np.intp] | None = None
        self._inertia: float | None = None
        self._validator = DataValidator()

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"KMeans({params})"

    def _check_params(self) -> None:
        # Kiểm tra khi fit vì set_params có thể thay đổi tham số sau khi khởi tạo.
        for name in ("n_clusters", "max_iter", "n_init"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} phải là số nguyên dương.")
        seed = self.random_state
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
        ):
            raise ValueError("random_state phải là số nguyên không âm hoặc None.")
        if (
            isinstance(self.tol, bool)
            or not isinstance(self.tol, (int, float, np.integer, np.floating))
            or not np.isfinite(self.tol)
            or self.tol < 0
        ):
            raise ValueError("tol phải là số hữu hạn không âm.")

    def fit(self, X: ArrayLike, y: NDArray[np.float64] | None = None) -> Self:
        """Thử nhiều bộ tâm ban đầu và giữ lần có J nhỏ nhất.

        Args:
            X: Mỗi hàng là một điểm, mỗi cột là một đặc trưng.
            y: Tham số dùng chung với Pipeline. K-Means không cần nhãn.

        Returns:
            Chính mô hình sau khi phân cụm.

        Raises:
            ValueError: Nếu dữ liệu, tham số không hợp lệ hoặc không đủ điểm phân biệt.
        """
        self._check_params()
        data = self._validator.check_array(X)
        rng = np.random.default_rng(self.random_state)

        def run() -> tuple[NDArray[np.float64], NDArray[np.intp], float]:
            initial = _init_centers(data, self.n_clusters, rng)
            return _run_once(data, initial, self.max_iter, self.tol)

        best = run()
        for _ in range(1, self.n_init):
            result = run()
            if result[2] < best[2]:
                best = result
        self._centers, self._labels, self._inertia = best
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Gán các điểm mới vào cụm gần nhất, giữ nguyên các tâm đã học.

        Args:
            X: Dữ liệu mới có cùng số đặc trưng với tập huấn luyện.

        Returns:
            Chỉ số cụm của từng điểm dưới dạng float64 theo giao diện BasePredictor.

        Raises:
            ValueError: Nếu chưa fit, dữ liệu không hợp lệ hoặc sai số đặc trưng.
        """
        if self._centers is None:
            raise ValueError("Cần gọi fit trước khi dự đoán.")
        data = self._validator.check_array(X)
        if data.shape[1] != self._centers.shape[1]:
            raise ValueError("Số đặc trưng phải khớp với lúc fit.")
        return _assign_labels(_squared_distances(data, self._centers)).astype(np.float64)

    def fit_predict(self, X: ArrayLike, y: NDArray[np.float64] | None = None) -> NDArray[np.intp]:
        """Phân cụm và trả về nhãn của các điểm vừa dùng để huấn luyện.

        Args:
            X: Dữ liệu cần phân cụm.
            y: Nhãn tùy chọn, không dùng trong quá trình phân cụm.

        Returns:
            Mảng nhãn nguyên theo thứ tự các hàng của X.
        """
        return self.fit(X, y).labels_

    @property
    def cluster_centers_(self) -> NDArray[np.float64]:
        """Trả về bản sao tọa độ các tâm cụm đã học."""
        if self._centers is None:
            raise ValueError("Cần gọi fit trước khi lấy tâm cụm.")
        return self._centers.copy()

    @property
    def labels_(self) -> NDArray[np.intp]:
        """Trả về bản sao nhãn cụm của tập huấn luyện."""
        if self._labels is None:
            raise ValueError("Cần gọi fit trước khi lấy nhãn cụm.")
        return self._labels.copy()

    @property
    def inertia_(self) -> float:
        """Trả về giá trị J của lần phân cụm tốt nhất."""
        if self._inertia is None:
            raise ValueError("Cần gọi fit trước khi lấy giá trị J.")
        return self._inertia
