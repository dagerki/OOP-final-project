import numpy as np
from numpy.typing import NDArray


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

