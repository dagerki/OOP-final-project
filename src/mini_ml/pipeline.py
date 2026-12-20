from typing import Protocol, Self, TypeAlias, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from collections.abc import Sequence

from mini_ml.base import BasePredictor

@runtime_checkable
class EstimatorStep(Protocol):
    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        pass

    def get_params(self, deep: bool = True) -> dict[str, object]:
        pass

    def set_params(self, **params: object) -> Self:
        pass

@runtime_checkable
class TransformerStep(EstimatorStep, Protocol):
    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        pass

@runtime_checkable
class PredictorStep(EstimatorStep, Protocol):
    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        pass

PipelineStep: TypeAlias = TransformerStep | PredictorStep


class Pipeline(BasePredictor):
    def __init__(
        self,
        steps: Sequence[tuple[str, PipelineStep]],
    ) -> None:
        super().__init__()
        self.steps = list(steps)
        self._is_fitted = False
        self._transformers: list[tuple[str, TransformerStep]] = []
        self._final_estimator: PredictorStep
        self._validate_steps()

    def _validate_steps(self) -> None:
        if not self.steps:
            raise ValueError("Chưa chọn các step cho Pipeline")

        seen_names: set[str] = set()
        
        for name, _ in self.steps:
            if not name.strip():
                raise ValueError("Không được để trống các steps")
            elif "__" in name:
                raise ValueError("Tên step không chứa kí tự '__' ") 
            elif name in seen_names:
                raise ValueError("Các step bị trùng nhau")
            seen_names.add(name)

        transformers: list[tuple[str, TransformerStep]] = []
        for name, estimator in self.steps[:-1]:
            if not isinstance(estimator, TransformerStep):
                raise TypeError("Hãy nhập đúng các bước Transformer")
            transformers.append((name, estimator))
        
        last_name, last_estimator = self.steps[-1]
        if not isinstance(last_estimator, PredictorStep): 
            raise TypeError(f"Bước cuối '{last_name}' phải là Predictor")

        self._transformers, self._final_estimator = transformers, last_estimator
            
    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64] | None = None,
    ) -> Self:
        X_cur = X
        for _, transformer in self._transformers:
            transformer.fit(X_cur, y)
            X_cur = transformer.transform(X_cur)
        self._final_estimator.fit(X_cur, y)
        self._is_fitted = True
        return self 

    def predict(
        self,
        X: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        if not self._is_fitted:
            raise ValueError("Cần gọi fit() trước khi gọi predict().")
        X_cur = X
        for _, transformer in self._transformers:
            X_cur = transformer.transform(X_cur)
        return self._final_estimator.predict(X_cur)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        params: dict[str, object] = {"steps": list(self.steps)}
        if not deep:
            return params
        for name, estimator in self.steps:
            params[name] = estimator
            for sub_name, sub_val in estimator.get_params(deep=True).items():
                params[f"{name}__{sub_name}"] = sub_val

        return params

    def set_params(self, **params: object) -> Self:
        if not params:
            return self

        if "steps" in params:
            raw_steps = params["steps"]
            if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)): 
                raise TypeError("Step nhập không đúng định dạng")
            new_steps: list[tuple[str, PipelineStep]] = []
            for item in raw_steps:
                if isinstance(item, tuple) and len(item) == 2:
                    if isinstance(item[0], str) and isinstance(item[1], (TransformerStep, PredictorStep)):
                        new_steps.append((item[0], item[1]))
                    else:
                        raise TypeError("Step định dạng sai kiểu của PipeLine")
                else:
                    raise TypeError("Định dạng của steps sai")
            self.steps = new_steps
            self._validate_steps()
        
        step_map = dict(self.steps)
        nested_params: dict[str, dict[str, object]] = {}
        steps_replaced = False
        for key, value in params.items():
            if key == "steps":
                continue
            if "__" in key:
                step_name, sub_param = key.split("__", 1)
                if step_name not in step_map:
                    raise ValueError("Tham số không nằm trong Steps")
                nested_params.setdefault(step_name, {})[sub_param] = value
            elif key in step_map:
                if not isinstance(value, (TransformerStep, PredictorStep)): 
                    raise TypeError("Step định dạng không hợp lệ")
                self.steps = [(name, value if name == key else est) for name, est in self.steps]
                steps_replaced = True
            else:
                raise ValueError(f"Tham số không hợp lệ: {key}")
        if steps_replaced:
            self._validate_steps()
            step_map = dict(self.steps)
        for step_name, sub_dict in nested_params.items():
            step_map[step_name].set_params(**sub_dict)
        self._is_fitted = False
        return self
                