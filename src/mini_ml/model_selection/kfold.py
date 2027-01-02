from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_ml.utils.data_validation import DataValidator


class KFold:
    """Chia dữ liệu thành K phần, mỗi phần lần lượt được dùng để đánh giá."""

    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: int | None = None) -> None:
        if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
            raise ValueError("Số fold phải là số nguyên từ 2 trở lên.")

        if not isinstance(shuffle, bool):
            raise TypeError("shuffle phải là True hoặc False.")

        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, int)
            or random_state < 0
        ):
            raise ValueError("random_state phải là số nguyên không âm hoặc None.")

        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self._validator = DataValidator()

    def get_n_splits(self) -> int:
        """Trả về số fold đã thiết lập."""
        return self.n_splits

    def split(self, X: ArrayLike, y: ArrayLike | None = None) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Chia chỉ số của các mẫu thành từng cặp train và validation.

        Args:
            X: Dữ liệu đầu vào, mỗi dòng ứng với một mẫu.
            y: Nhãn của các mẫu nếu có, chỉ dùng để kiểm tra số lượng mẫu.

        Returns:
            Generator trả về từng cặp chỉ số train và validation.
        """
        X_checked = self._validator.check_array(X, ensure_2d=False)
        n_samples = X_checked.shape[0]

        if self.n_splits > n_samples:
            raise ValueError("Số fold không được lớn hơn số mẫu.")

        if y is not None:
            y_checked = self._validator.check_y(y, multi_output=True)
            if y_checked.shape[0] != n_samples:
                raise ValueError("X và y phải có cùng số mẫu.")

        indices = np.arange(n_samples, dtype=np.intp)

        if self.shuffle:
            rng = np.random.default_rng(self.random_state)
            rng.shuffle(indices)

        return self._iter_folds(indices, self.n_splits)

    @staticmethod
    def _iter_folds(
        indices: NDArray[np.intp], n_splits: int
    ) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Mỗi lần lấy một fold, chỉ tạo hai mảng chỉ số của vòng đó."""
        base_size, remainder = divmod(len(indices), n_splits)
        start = 0

        for i in range(n_splits):
            stop = start + base_size

            if i < remainder:
                stop += 1

            # Nếu người dùng sửa val_idx thì các fold sau vẫn giữ đúng chỉ số.
            val_idx = indices[start:stop].copy()
            train_idx = np.concatenate((indices[:start], indices[stop:]))

            yield train_idx, val_idx
            start = stop
