import numpy as np
from numpy.typing import NDArray
from mini_ml.utils.data_validation import DataValidator

def MSE(y_pred:  NDArray[np.float64], y_true:  NDArray[np.float64]) -> float:
    validator = DataValidator()
    y_pred = validator.check_array(y_pred, ensure_2d = False)
    y_true = validator.check_array(y_true, ensure_2d = False)
        

    return float(np.mean((y_pred - y_true) ** 2))



if __name__ == "__main__":
    y_pred = np.array([1,2,3,4])
    y_true = np.array([4,5,6,7])
    print(MSE(y_pred, y_true))
