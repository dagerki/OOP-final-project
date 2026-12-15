import numpy as np
from numpy.typing import NDArray

def MSE(y_pred:  NDArray[np.float64], y_true:  NDArray[np.float64]) -> float:
    return float(np.mean((y_pred - y_true) ** 2))
