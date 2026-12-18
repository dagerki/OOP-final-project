from typing import Self

import numpy as np
from numpy.typing import NDArray

from mini_ml.base import BaseEstimator, BasePredictor, BaseTransformer


class Pipeline(BasePredictor):
    def __init__(
        self,
        steps: list[tuple[str, BaseEstimator]],
    ) -> None:
        super().__init__()
        self.steps = list(steps)
        self._is_fitted = False
        self._validate_steps()

    def _validate_steps(self) -> None:
        raise NotImplemented

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64] | None = None,
    ) -> Self:
        raise NotImplementedError

    def predict(
        self,
        X: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        raise NotImplementedError

    def get_params(self, deep: bool = True) -> dict[str, object]:
        raise NotImplementedError

    def set_params(self, **params: object) -> Self:
        raise NotImplementedError