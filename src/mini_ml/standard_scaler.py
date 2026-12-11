import numpy as np
from numpy.typing import NDArray

class StandardScaler:
    def __init__(self) -> None:
        self._mean: NDArray[np.float64] | None = None
        self._scale: NDArray[np.float64] | None = None
        self._n_features: int | None = None 

    def fit(self, X: NDArray[np.float64], y:object = None) -> 'StandardScaler':
        self._mean = np.mean(X, axis = 0)
        scale = np.std(X, ddof = 0, axis = 0)
        scale[scale == 0] = 1
        self._scale = scale
        self._n_features = X.shape[1]
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if (self._mean is None) or (self._scale is None):
            raise ValueError("Call fit before transform.")
        if X.shape[1] != self._n_features:
            raise ValueError("X has a different number of features than the fitted data.")
        X_scale = (X - self._mean) / self._scale
        return X_scale

    def fit_transform(self, X: NDArray[np.float64], y:object = None) -> NDArray[np.float64]:
        self.fit(X, y)
        return self.transform(X)
