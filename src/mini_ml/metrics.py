import numpy as np
from numpy.typing import NDArray
from mini_ml.utils.data_validation import DataValidator

def MSE(y_pred:  NDArray[np.float64], y_true:  NDArray[np.float64]) -> float:
    
    validator = DataValidator()
    y_pred = validator.check_array(y_pred, ensure_2d=False)
    y_true = validator.check_array(y_true, ensure_2d=False)
        

    return float(np.mean((y_pred - y_true) ** 2))

def accuracy_score(
    y_pred: NDArray[np.float64],
    y_true: NDArray[np.float64],
    normalize: bool = True,
    multi_label: bool = True,
) -> float:
    validator = DataValidator()

    y_true = validator.check_y(y_true, multi_output=multi_label)
    y_pred = validator.check_y(y_pred, multi_output=multi_label)

    if y_true.shape != y_pred.shape:
        raise ValueError("Inconsistent input shapes")

    if multi_label:
        if y_true.ndim != 2:
            raise ValueError("Expected a 2D array when multi_label is True")
        correct = np.sum(np.all(y_true == y_pred, axis=1))
    else:
        correct = np.sum(y_true == y_pred)

    if normalize:
        return float(correct / len(y_true))

    return int(correct)
    

if __name__ == "__main__":
    y_true = np.array([0.0, 1.0, 1.0, 0.0])
    y_pred = np.array([0.0, 1.0, 0.0, 0.0])
    print(accuracy_score(y_true, y_pred, True, False))
