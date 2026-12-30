from pathlib import Path
import json
from types import TracebackType
from typing import Literal, TextIO, Any, ClassVar, Self
from mini_ml.exceptions import PersistenceError
from mini_ml.utils.data_validation import DataValidator
from mini_ml.base import BaseEstimator
import numpy as np

class JsonFileContext:
    """Context Manager quản lý mở, đóng và dọn dẹp file JSON."""

    def __init__(self, path: str | Path, mode: Literal["r", "w"] = "r") -> None:
        self._path = Path(path)
        self._mode: Literal["r", "w"] = mode
        self._file: TextIO | None = None

    def __enter__(self) -> TextIO:
        if self._mode == "r" and not self._path.exists():
            raise PersistenceError(f'Không tìm thất file: {self._path}')
        try:
            if self._mode == 'w':
                self._path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self._path.open(self._mode, encoding="utf-8")
        except OSError as err:
            raise PersistenceError(f"Không thể mở file '{self._path}': {err}") from err
        return self._file

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None) -> None:
        if self._file is not None:
            self._file.close()
        if exc_type is not None and self._mode == "w" and self._path.exists(): 
            self._path.unlink()

def _encode_value( value: object) -> object:
    if isinstance(value, np.ndarray):
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype)}
    elif isinstance(value, np.generic):
        item: object = value.item()
        return item
    elif isinstance(value, tuple):
        return {"__tuple__": [_encode_value(v) for v in value]}
    elif isinstance(value, list):
        return [_encode_value(v) for v in value]
    elif isinstance(value, dict):
        return {str(k): _encode_value(v) for k, v in value.items()}
    elif isinstance(value, (int, float, bool, str)) or value is None:
        return value
    else:
        raise PersistenceError(f"Không hỗ trợ lưu kiểu '{type(value).__name__}' sang JSON.")

def _decode_value(value: object) -> Any:
    if isinstance(value, dict):
        if "__ndarray__" in value and "dtype" in value:
            return np.array(value["__ndarray__"], dtype=str(value["dtype"]))
        if "__tuple__" in value and isinstance(value["__tuple__"], list):
            return tuple(_decode_value(v) for v in value["__tuple__"])
        else:
            return {k: _decode_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_value(v) for v in value]
    return value

class JsonPersistenceMixin:
    """Mixin cung cấp khả năng lưu và load file."""
    FORMAT_VERSION: ClassVar[str] = "1.0"

    def to_dict(self) -> dict[str, object]:
        """Chuyển đổi toàn bộ thông tin về đối tượng hiện tại thành một từ điển."""
        raw_params = (
            self.get_params(deep=False)
            if isinstance(self, BaseEstimator)
            else {}
        )
        params = {k: _encode_value(v) for k, v in raw_params.items()}

        state: dict[str, object] = {}
        for attr, val in self.__dict__.items():
            if attr in params or isinstance(val, DataValidator):
                continue    
            state[attr] = _encode_value(val)

        return {"format_version": self.FORMAT_VERSION, "class_name": type(self).__name__, "params": params, "state": state}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        """Dựng lại đối tượng từ một từ điển theo đúng format đã lưu."""
        if data.get("format_version") != cls.FORMAT_VERSION:
            raise PersistenceError(f"Phiên bản JSON '{data.get('format_version')}' không tương thích với '{cls.FORMAT_VERSION}'.")
        if data.get("class_name") != cls.__name__:
            raise PersistenceError(f"Dữ liệu thuộc lớp '{data.get('class_name')}', không khớp với '{cls.__name__}'.")
        raw_params = data.get("params") 
        raw_state = data.get("state")
        if not isinstance(raw_params, dict):
            raise PersistenceError("Trường 'params' trong JSON bắt buộc phải là kiểu dict.")
        if not isinstance(raw_state, dict):
            raise PersistenceError("Trường 'state' trong JSON bắt buộc phải là kiểu dict.")
        decoded_params: dict[str, Any] = {str(k): _decode_value(v) for k, v in raw_params.items()}
        instance = cls(**decoded_params)
        for attr, val in raw_state.items(): 
            setattr(instance, str(attr), _decode_value(val))
        return instance

    def save_json(self, path: str | Path) -> None:
        """Lưu từ điển thông tin của một đối tượng thành một file JSON."""
        payload = self.to_dict()
        with JsonFileContext(path, "w") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

    @classmethod 
    def load_json(cls, path: str | Path) -> Self:
        """Đọc và tải lại đối tượng được lưu dưới dạng file JSON."""
        with JsonFileContext(path, "r") as file:
            try:
                data = json.load(file)
            except json.JSONDecodeError as err:
                raise PersistenceError(f"File JSON '{path}' bị lỗi cú pháp: {err}") from err
        if not isinstance(data, dict): 
            raise PersistenceError(f"Nội dung gốc của file JSON phải là dict, nhận được '{type(data).__name__}'.")
        return cls.from_dict(data)
            