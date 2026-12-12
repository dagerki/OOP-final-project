import numpy as np

def MSE(y_pred: list, y_true: list) -> float:
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    return float(np.mean((y_pred - y_true) ** 2))
