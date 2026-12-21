from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy.typing import NDArray

from inspect import signature

class BaseEstimator(ABC):

    @abstractmethod
    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        pass

    def get_params(self, deep: bool = True) -> dict[str, object]:
        params: dict[str, object] = {}

        parameters = signature(type(self).__init__).parameters

        for name in parameters:
            if name == "self":
                continue

            value = getattr(self, name)
            params[name] = value

            if deep and isinstance(value, BaseEstimator):
                for sub_name, sub_value in value.get_params().items():
                    params[f"{name}__{sub_name}"] = sub_value

        return params

    def set_params(self, **params: object) -> Self:
        valid_params = self.get_params(deep=False)

        for name in params:
            if name not in valid_params:
                raise ValueError(f"Tham số không hợp lệ: {name}")

        for name, value in params.items():
            setattr(self, name, value)

        return self

class BasePredictor(BaseEstimator, ABC):
    @abstractmethod
    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        pass

class BaseTransformer(BaseEstimator, ABC):
    @abstractmethod
    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        pass

    def fit_transform(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
        self.fit(X, y)
        return self.transform(X)