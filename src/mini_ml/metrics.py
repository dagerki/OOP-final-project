import numpy as np
from numpy.typing import NDArray
from mini_ml.utils.data_validation import DataValidator

def MSE(y_pred:  NDArray[np.float64], y_true:  NDArray[np.float64]) -> float:
    """Return the mean squared error between predictions and true values.

    Args:
        y_pred: Predicted values in a one- or two-dimensional array.
        y_true: True values in a one- or two-dimensional array.

    Returns:
        The mean of the squared differences as a float.

    Raises:
        ValueError: If an input is empty, has an invalid shape, or contains
            NaN or infinity.
    """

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
    """Return the fraction or count of correctly predicted labels.

    Args:
        y_pred: Predicted labels.
        y_true: True labels.
        normalize: Return the fraction of correct predictions if True;
            otherwise, return their count.
        multi_label: Treat each row of a two-dimensional array as one
            prediction if True; otherwise, compare one-dimensional labels.

    Returns:
        The fraction of correct predictions as a float when normalized,
        or the number of correct predictions as an int otherwise.

    Raises:
        ValueError: If the inputs are invalid, their shapes differ, or
            multi_label is True and an input is not two-dimensional.
    """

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
