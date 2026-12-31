from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from mini_ml.base import BaseTransformer
from mini_ml.utils.data_validation import DataValidator, FloatArray


class MinMaxScaler(BaseTransformer):
    def __init__(
        self,
        feature_range: tuple[float, float] = (0, 1),
        *,
        copy: bool = True,
        clip: bool = False,
    ) -> None:
        if len(feature_range) != 2:
            raise ValueError("feature_range must contain exactly two values.")

        self.feature_range = feature_range
        self.copy = copy
        self.clip = clip
        self.feature_range_min = float(feature_range[0])
        self.feature_range_max = float(feature_range[1])
        if not np.isfinite([self.feature_range_min, self.feature_range_max]).all():
            raise ValueError("feature_range must contain finite values.")
        if self.feature_range_min >= self.feature_range_max:
            raise ValueError("Minimum of feature_range must be smaller than maximum.")

        self._validator = DataValidator()
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        data = self._validator.check_array(X, allow_nan=True)
        self.n_samples_seen_, self.n_features_in_ = data.shape
        self.data_min_ = np.nanmin(data, axis=0)
        self.data_max_ = np.nanmax(data, axis=0)
        self.data_range_ = self.data_max_ - self.data_min_

        safe_range = self.data_range_.copy()
        safe_range[safe_range == 0] = 1.0
        self.scale_ = (self.feature_range_max - self.feature_range_min) / safe_range
        self.min_ = self.feature_range_min - self.data_min_ * self.scale_
        return self

    def _prepare_transform(self, X: ArrayLike) -> FloatArray:
        if self.n_features_in_ is None:
            raise ValueError("Call fit before transforming data.")

        data = self._validator.check_array(X, allow_nan=True)
        if data.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data.")
        return data.copy() if self.copy else data

    def transform(self, X: ArrayLike) -> FloatArray:
        data = self._prepare_transform(X)
        data *= self.scale_
        data += self.min_
        if self.clip:
            np.clip(data, self.feature_range_min, self.feature_range_max, out=data)
        return data

    def inverse_transform(self, X: ArrayLike) -> FloatArray:
        data = self._prepare_transform(X)
        data -= self.min_
        data /= self.scale_
        return data
