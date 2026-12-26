# Mini scikit-learn (`mini_ml`)

Đồ án cuối kỳ môn **Phương pháp lập trình hướng đối tượng (Python)** – HK1 2026–2027 (Đề tài 6: Mini scikit-learn).

## Thành viên nhóm

| STT | Họ và tên | MSSV |
| :-: | :--- | :--- |
| 1 | Phạm Đặng Ngọc Anh | 25122060 |
| 2 | Đặng Trung Hiếu | 25122067 |
| 3 | Hoàng Ngọc Nhật Khiêm | 25122073 |

## Cấu trúc thư mục

```text
OOP-final-project/
├── pyproject.toml       # Cấu hình package, Ruff, mypy, pytest
├── README.md            # Thông tin nhóm, hướng dẫn cài đặt và chạy
├── docs/                # Đề xuất, sơ đồ lớp, đặc tả dữ liệu
├── data/                # Dữ liệu mẫu nhỏ phục vụ chạy thử
├── src/mini_ml/         # Mã nguồn thư viện (base, models, preprocessing, model_selection, utils, pipeline, metrics)
└── tests/               # Bộ kiểm thử đơn vị (pytest)
```

## Thiết lập môi trường

Yêu cầu **Python 3.12 trở lên**. Chạy các lệnh dưới đây tại thư mục gốc của repo.

### Windows (PowerShell)

Tạo và kích hoạt môi trường ảo:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn kích hoạt môi trường, có thể dùng trực tiếp
`.\.venv\Scripts\python.exe` thay cho `python` trong các lệnh bên dưới.

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Cài package và công cụ phát triển

Sau khi kích hoạt môi trường:

```bash
python -m pip install -e .
python -m pip install ruff mypy pytest pytest-cov
```

Lệnh đầu cài package `mini-ml` ở chế độ editable cùng các dependency được khai
báo trong `pyproject.toml` (`numpy`). Kiểm tra lại Python và package đang dùng:

```bash
python --version
python -c "import sys, mini_ml; print(sys.executable); print(mini_ml.__file__)"
```

## Cách chạy thử

Chạy các ví dụ mẫu trực tiếp từ thư mục gốc của repo:

```bash
# Chia tập train/test trên bộ dữ liệu thời tiết mẫu
python -m mini_ml.model_selection.train_test_split

# Tính thử chỉ số đánh giá accuracy_score
python -m mini_ml.metrics
```

Ví dụ ghép `StandardScaler` và `LinearRegression` bằng `Pipeline`:

```bash
python -c "import numpy as np; from mini_ml.pipeline import Pipeline; from mini_ml.preprocessing.standard_scaler import StandardScaler; from mini_ml.models.linear_regression import LinearRegression; X = np.array([[1.0], [2.0], [3.0], [4.0]]); y = np.array([3.0, 5.0, 7.0, 9.0]); pipe = Pipeline([('scaler', StandardScaler()), ('lr', LinearRegression())]).fit(X, y); print(pipe.predict(np.array([[5.0], [6.0]])))"
```

## Chạy kiểm tra chất lượng mã nguồn

Chạy tại thư mục gốc của repo bằng Python của môi trường ảo:

```bash
python -m ruff check .
python -m mypy --strict src
python -m pytest
```

Ruff và mypy đọc cấu hình trong `pyproject.toml` (đã bật `mypy --strict` và kiểm tra docstring cho `src/`).

Chạy kèm báo cáo độ phủ kiểm thử (coverage):

```bash
python -m pytest --cov=src --cov-report=term-missing
```
