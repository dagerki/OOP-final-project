from typing import Protocol, Self, TypeAlias, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from collections.abc import Sequence

from mini_ml.base import BasePredictor

@runtime_checkable
class EstimatorStep(Protocol):
    """Giao thức quy định giao diện chung cho các bước trong Pipeline."""

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> Self:
        """Học các tham số từ dữ liệu huấn luyện."""
        pass

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Lấy từ điển chứa các siêu tham số hiện tại của bước."""
        pass

    def set_params(self, **params: object) -> Self:
        """Cập nhật giá trị các siêu tham số cho bước."""
        pass

@runtime_checkable
class TransformerStep(EstimatorStep, Protocol):
    """Giao thức quy định cho các bước tiền xử lý và biến đổi dữ liệu trung gian."""
    
    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Biến đổi dữ liệu đầu vào dựa trên thông số đã học."""
        pass

@runtime_checkable
class PredictorStep(EstimatorStep, Protocol):
    """Giao thức quy định cho các mô hình thực hiện dự đoán hoặc phân cụm cuôi PipeLine."""

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Dự đoán đầu ra cho dữ liệu mới dựa trên mô hình đã học."""
        pass

PipelineStep: TypeAlias = TransformerStep | PredictorStep


class Pipeline(BasePredictor):
    """Quy trình ghép nối tuần tự các bước biến đổi dữ liệu với một mô hình dự đoán.

    Các bước đứng trước thực hiện học và biến đổi dữ liệu lần lượt, bước cuối cùng
    nhận dữ liệu đã biến đổi để huấn luyện và đưa ra dự đoán.

    Args:
        steps: Danh sách các cặp (tên_bước, đối_tượng) thực hiện theo thứ tự.
            Các bước trung gian phải thỏa TransformerStep và bước cuối phải thỏa
            PredictorStep.
    """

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
        """Huấn luyện tuần tự các bước biến đổi trung gian và mô hình cuối cùng.

        Args:
            X: Mảng dữ liệu đặc trưng huấn luyện, kích thước (n_samples, n_features).
            y: Mảng nhãn hoặc giá trị mục tiêu tương ứng, mặc định là None.

        Returns:
            Chính đối tượng Pipeline sau khi đã huấn luyện toàn bộ các bước.
        """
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
        """Áp dụng các phép biến đổi đã học và dự đoán kết quả bằng mô hình cuối.

        Args:
            X: Mảng dữ liệu đặc trưng cần dự đoán, kích thước (n_samples, n_features).

        Returns:
            Mảng kết quả dự đoán trả về từ bước mô hình cuối cùng.

        Raises:
            ValueError: Nếu Pipeline chưa được huấn luyện bằng fit trước khi gọi.
        """
        if not self._is_fitted:
            raise ValueError("Cần gọi fit() trước khi gọi predict().")
        X_cur = X
        for _, transformer in self._transformers:
            X_cur = transformer.transform(X_cur)
        return self._final_estimator.predict(X_cur)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Truy xuất cấu hình các bước và siêu tham số trong Pipeline.

        Args:
            deep: Nếu là True, trả về thêm từng đối tượng bước theo tên và toàn bộ
                siêu tham số con dưới dạng ``tên_bước__tham_số``.

        Returns:
            Từ điển ánh xạ tên tham số sang giá trị hiện tại.
        """
        params: dict[str, object] = {"steps": list(self.steps)}
        if not deep:
            return params
        for name, estimator in self.steps:
            params[name] = estimator
            for sub_name, sub_val in estimator.get_params(deep=True).items():
                params[f"{name}__{sub_name}"] = sub_val

        return params

    def set_params(self, **params: object) -> Self:
        """Cập nhật danh sách bước, thay thế bước lẻ hoặc chỉnh siêu tham số con.

        Sau khi cập nhật cấu hình, trạng thái huấn luyện của Pipeline sẽ được đặt
        lại để yêu cầu huấn luyện mới.

        Args:
            **params: Các tham số cần cập nhật, hỗ trợ khóa ``steps``, tên bước
                trực tiếp hoặc cú pháp lồng nhau ``tên_bước__tham_số``.

        Returns:
            Chính đối tượng Pipeline sau khi cập nhật cấu hình.

        Raises:
            TypeError: Nếu cấu trúc steps hoặc đối tượng bước thay thế sai giao thức.
            ValueError: Nếu tên bước hoặc tên tham số không tồn tại trong Pipeline.
        """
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
                