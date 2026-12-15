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

