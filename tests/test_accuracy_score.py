from mini_ml.metrics import accuracy_score
import pytest
import numpy as np


def main() -> None:
    # Test with 1D array and normalized accuracy
    y_true_1D = [1, 0, 1, 1]
    y_pred_1D = [1, 1, 1, 0]
    actual_1D = accuracy_score(y_pred_1D, y_true_1D, multi_label=False)
    expected_1D = 0.5
    np.testing.assert_allclose(actual_1D, expected_1D)

    # Test with 1D string labels and unnormalized accuracy
    y_true_string = ["cat", "dog", "cat", "bird"]
    y_pred_string = ["cat", "cat", "cat", "bird"]
    actual_string = accuracy_score(y_pred_string, y_true_string, normalize=False, multi_label=False)
    expected_string = 3
    assert actual_string == expected_string
    assert isinstance(actual_string, int)

    # Test with 2D multi-label input
    y_true_2D = [[1, 0], [0, 1], [1, 1], [0, 0]]
    y_pred_2D = [[1, 0], [0, 0], [1, 1], [1, 0]]
    actual_2D = accuracy_score(y_pred_2D, y_true_2D)
    expected_2D = 0.5
    np.testing.assert_allclose(actual_2D, expected_2D)

    # Test with 2D string labels and unnormalized accuracy
    y_true_2D_string = [["red", "small"], ["blue", "large"]]
    y_pred_2D_string = [["red", "small"], ["blue", "small"]]
    actual_2D_string = accuracy_score(y_pred_2D_string, y_true_2D_string, normalize=False)
    expected_2D_string = 1
    assert actual_2D_string == expected_2D_string

    # Test with all predictions correct
    y_true_correct = [0, 1, 1]
    actual_correct = accuracy_score(y_true_correct, y_true_correct, multi_label=False)
    np.testing.assert_allclose(actual_correct, 1.0)


if __name__ == "__main__":
    main()
