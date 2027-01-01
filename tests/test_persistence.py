from pathlib import Path
import numpy as np
import pytest
from mini_ml.exceptions import MLError, NotFittedError, PersistenceError
from mini_ml.models.linear_regression import LinearRegression
from mini_ml.preprocessing.standard_scaler import StandardScaler
from mini_ml.utils.persistence import JsonFileContext

def test_linear_regression_save_and_load_json(tmp_path: Path) -> None:
    X_train = np.array([[1.0], [2.0], [3.0]])
    y_train = np.array([3.0, 5.0, 7.0])
    X_test = np.array([[4.0], [5.0]])
    model = LinearRegression().fit(X_train, y_train)
    file_path = tmp_path / "models" / "lr.json"
    model.save_json(file_path)
    loaded = LinearRegression.load_json(file_path)
    assert file_path.exists()
    np.testing.assert_allclose(loaded.predict(X_test), model.predict(X_test))

def test_standard_scaler_save_and_load_json(tmp_path: Path) -> None:
    X_train = np.array([[2.0, 10.0], [6.0, 10.0]])
    X_test = np.array([[8.0, 10.0]])
    scaler = StandardScaler().fit(X_train)
    file_path = tmp_path / "scaler.json"
    scaler.save_json(file_path)
    loaded = StandardScaler.load_json(file_path)
    np.testing.assert_allclose(loaded.transform(X_test), scaler.transform(X_test))

def test_context_manager_cleans_up_on_write_error(tmp_path: Path) -> None:
    partial_path = tmp_path / "partial.json"
    with pytest.raises(RuntimeError):
        with JsonFileContext(partial_path, "w") as file:
            file.write("{")
            raise RuntimeError("Lỗi giữa chừng")
    assert not partial_path.exists()

def test_load_json_invalid_cases(tmp_path: Path) -> None:
    with pytest.raises(PersistenceError):
        LinearRegression.load_json(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{hong_json", encoding="utf-8")
    with pytest.raises(PersistenceError):
        LinearRegression.load_json(bad)
    StandardScaler().fit(np.array([[1.0], [2.0]]))
    scaler_path = tmp_path / "s.json"
    StandardScaler().fit(np.array([[1.0], [2.0]])).save_json(scaler_path)
    with pytest.raises(PersistenceError):
        LinearRegression.load_json(scaler_path)
    with pytest.raises(PersistenceError):
        LinearRegression.from_dict({"format_version": "9.9", "class_name": "LinearRegression", "params": {}, "state": {}})

def test_not_fitted_exception_hierarchy() -> None:
    with pytest.raises(NotFittedError): 
        LinearRegression().predict(np.array([[1.0]]))
    with pytest.raises(MLError):
        StandardScaler().transform(np.array([[1.0]])) 