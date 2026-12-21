import numpy as np
from numpy.typing import NDArray


def _squared_distances(X: NDArray[np.float64], centers: NDArray[np.float64]) -> NDArray[np.float64]:
    new_X = X[:, np.newaxis, :]
    new_centers = centers[np.newaxis, :, :]
    diff = new_X - new_centers
    square = diff ** 2
    squared_distances: NDArray[np.float64] = np.sum(square, axis=-1)
    return squared_distances

def _assign_labels(squared_distances: NDArray[np.float64]) -> NDArray[np.intp]:
    labels: NDArray[np.intp] = np.argmin(squared_distances, axis=1)
    return labels

def _update_centers(X: NDArray[np.float64], labels: NDArray[np.intp], centers: NDArray[np.float64]) -> NDArray[np.float64]:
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
    rows = np.arange(np.shape(labels)[0])
    values = squared_distances[rows, labels]
    return float(sum(values))

