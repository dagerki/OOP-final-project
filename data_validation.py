import numpy as np
import warnings


class data_validation:
    def check_array(self, X, *, ensure_2d=True, allow_nan=False):
        X = np.asarray(X)

        # Kiểm tra số phức
        if np.iscomplexobj(X):
            raise ValueError("Complex data is not supported")

        # Chuyển đổi sang dữ liệu số
        X = np.asarray(X, dtype=np.float64)

        # Kiểm tra số chiều
        if X.ndim == 0 or X.ndim > 2:
            raise ValueError("Expected a 1D or 2D array")

        if ensure_2d and X.ndim != 2:
            raise ValueError(
                "Expected 2D array. "
                "Use X.reshape(-1, 1) for a single feature."
            )

        # Kiểm tra mảng rỗng
        if X.size == 0:
            raise ValueError("X must not be empty")

        # Kiểm tra Infinity
        if np.any(np.isinf(X)):
            raise ValueError("X contains infinity")

        # Kiểm tra NaN
        if not allow_nan and np.any(np.isnan(X)):
            raise ValueError("X contains NaN")

        return X

    def check_y(self, y, *, y_numeric=False, multi_output=False):
        y_original = np.asarray(y, dtype=object)
        y = np.asarray(y)

        # Kiểm tra số phức
        if np.iscomplexobj(y):
            raise ValueError("Complex data is not supported")

        # Kiểm tra mảng rỗng
        if y.size == 0:
            raise ValueError("y must not be empty")

        # Kiểm tra số chiều
        if y.ndim == 0 or y.ndim > 2:
            raise ValueError("Invalid shape of y")

        # Xử lý single-output
        if not multi_output:
            if y.ndim == 2:
                if y.shape[1] == 1:
                    warnings.warn(
                        "A column-vector y was passed "
                        "when a 1D array was expected."
                    )

                    y = y.ravel()
                else:
                    raise ValueError("y must be a 1D array")

        # Kiểm tra giá trị thiếu trước khi ép kiểu
        for value in y_original.flat:
            if value is None:
                raise ValueError("y contains missing values")

            if isinstance(value, (float, np.floating)):
                if not np.isfinite(value):
                    raise ValueError("y contains NaN or infinity")

        # Chuyển sang dữ liệu số nếu dùng cho Regression
        if y_numeric:
            y = np.asarray(y, dtype=np.float64)

        # Kiểm tra dữ liệu số
        if np.issubdtype(y.dtype, np.number):
            if not np.all(np.isfinite(y)):
                raise ValueError("y contains NaN or infinity")

        return y

    def data_validation(self, X, y=None,*, ensure_2d=True, allow_nan=False, y_numeric=False, multi_output=False):
        X = self.check_array(X, ensure_2d=ensure_2d, allow_nan=allow_nan)

        if y is None:
            return X

        y = self.check_y(y, y_numeric=y_numeric, multi_output=multi_output)

        # Kiểm tra số lượng samples
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"Inconsistent number of samples: "
                f"X has {X.shape[0]}, y has {y.shape[0]}"
            )

        return X, y