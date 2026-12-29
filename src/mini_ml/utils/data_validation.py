import warnings
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]
LabelArray: TypeAlias = NDArray[Any]

class DataValidator:
    """Validate feature matrices and target arrays for estimators and metrics."""
    
    def check_array(self, X: ArrayLike, *, ensure_2d: bool = True, allow_nan: bool = False) -> FloatArray:
        """Convert an array-like input to a validated float array.

        Args:
            X: Input values to validate.
            ensure_2d: Require a two-dimensional array if True.
            allow_nan: Permit NaN values if True.

        Returns:
            A one- or two-dimensional array of float64 values.

        Raises:
            ValueError: If the input is complex, empty, has an invalid shape,
                contains infinity, or contains NaN when NaN is not allowed.
        """
        if X is None:
            raise ValueError("X must not be None")
        X_array = np.asarray(X)

        # Kiểm tra số phức
        if np.iscomplexobj(X_array):
            raise ValueError("Complex data is not supported")

        if X_array.dtype == object:
            for value in X_array.flat:
                if isinstance(value, (complex, np.complexfloating)):
                    raise ValueError("Complex data is not supported")

        # Chuyển đổi sang dữ liệu số
        X_numeric: FloatArray = np.asarray(X_array, dtype=np.float64)

        # Kiểm tra số chiều
        if X_numeric.ndim == 0 or X_numeric.ndim > 2:
            raise ValueError("Expected a 1D or 2D array")

        if ensure_2d and X_numeric.ndim != 2:
            raise ValueError(
                "Expected 2D array. "
                "Use X.reshape(-1, 1) for a single feature."
            )

        # Kiểm tra mảng rỗng
        if X_numeric.size == 0:
            raise ValueError("X must not be empty")

        # Kiểm tra Infinity
        if np.any(np.isinf(X_numeric)):
            raise ValueError("X contains infinity")

        # Kiểm tra NaN
        if not allow_nan and np.any(np.isnan(X_numeric)):
            raise ValueError("X contains NaN")

        return X_numeric

    def check_y(self, y: ArrayLike, *, y_numeric: bool =False, multi_output: bool =False) -> LabelArray:
        """Validate target values and optionally convert them to floats.

        Args:
            y: Target values to validate.
            y_numeric: Convert target values to float64 if True.
            multi_output: Allow two-dimensional targets if True. Otherwise,
                flatten a single-column target with a warning.

        Returns:
            The validated target array.

        Raises:
            ValueError: If targets have an invalid structure or shape, contain
                missing or non-finite values, or mix numeric and string labels.
        """
        try:
            y_original = np.asarray(y, dtype=object)
            y_array: LabelArray = np.asarray(y)
        except(TypeError, ValueError) as err:
            raise ValueError ("y must be a regular array-like structure") from err

        # Kiểm tra số phức
        if np.iscomplexobj(y_array):
            raise ValueError("Complex data is not supported")

        # Kiểm tra mảng rỗng
        if y_array.size == 0:
            raise ValueError("y must not be empty")

        # Kiểm tra số chiều
        if y_array.ndim == 0 or y_array.ndim > 2:
            raise ValueError("Invalid shape of y")
            
        # Xử lý single-output
        if not multi_output and y_array.ndim == 2:
            if y_array.shape[1] == 1:
                warnings.warn(
                    "A column-vector y was passed "
                    "when a 1D array was expected.",
                    stacklevel=2
                )

                y_array = y_array.ravel()
            else:
                raise ValueError("y must be a 1D array")

        if not y_numeric:
            has_string = any(
                isinstance(value, (str, np.str_))
                for value in y_original.flat
            )
            has_number = any(
                isinstance(value, (int, float, np.integer, np.floating))
                for value in y_original.flat
            )

            if has_string and has_number:
                raise ValueError("y must not mix numeric and string labels")


        # Kiểm tra giá trị thiếu trước khi ép kiểu
        for value in y_original.flat:
            if value is None:
                raise ValueError("y contains missing values")

            if isinstance(value, (float, np.floating)):
                if not np.isfinite(value):
                    raise ValueError("y contains NaN or infinity")

            if isinstance(value, (complex, np.complexfloating)):
                raise ValueError("Complex data is not supported")


        # Chuyển sang dữ liệu số nếu dùng cho Regression
        if y_numeric:
            try:
                y_array = np.asarray(y_array, dtype=np.float64)
            except (TypeError, ValueError) as err:
                raise ValueError("y must contain numeric values") from err


        # Kiểm tra dữ liệu số
        if np.issubdtype(y_array.dtype, np.number):
            if not np.all(np.isfinite(y_array)):
                raise ValueError("y contains NaN or infinity")

        return y_array

    def validate_data(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        *,
        ensure_2d: bool = True,
        allow_nan: bool = False,
        y_numeric: bool = False,
        multi_output: bool = False,
        allow_none_y: bool = False,
    ) -> FloatArray | tuple[FloatArray, LabelArray]:
        """Validate feature values and handle an optional target array.

        Args:
            X: Feature values to validate.
            y: Target values, or None if targets are omitted.
            ensure_2d: Require two-dimensional feature values if True.
            allow_nan: Permit NaN in feature values if True.
            y_numeric: Request numeric target values.
            multi_output: Request support for multi-output targets.
            allow_none_y: Return only the validated features when y is None.

        Returns:
            The validated feature array when y is None and allow_none_y is
            True. The declared return type also includes a feature and target
            pair, but the current implementation cannot reach that return
            path when y is provided.

        Raises:
            ValueError: If feature validation fails or y is None when
                allow_none_y is False.
            UnboundLocalError: If y is provided, because the current
                implementation does not initialize y_checked on that path.
        """
        X_checked = self.check_array(X, ensure_2d=ensure_2d, allow_nan=allow_nan)
        
        if y is None:
            if allow_none_y:
                if y is None:
                    return X_checked
            else:
                raise ValueError("y can not be None in this sample")

        y_checked = self.check_y(y, y_numeric=y_numeric, multi_output=multi_output)

        # Kiểm tra số lượng samples
        if X_checked.shape[0] != y_checked.shape[0]:
            raise ValueError(
                f"Inconsistent number of samples: "
                f"X has {X_checked.shape[0]}, y has {y_checked.shape[0]}"
            )

        return X_checked, y_checked
