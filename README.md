# OOP-final-project
Đồ án môn OOP TNT2 2026-2027

## Thiết lập môi trường

Yêu cầu Python 3.12 trở lên. Chạy các lệnh dưới đây tại thư mục gốc của repo.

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
báo trong `pyproject.toml`, bao gồm NumPy. Chế độ này cho phép import `mini_ml`
từ `src/mini_ml` trong khi phát triển.

Kiểm tra Python và package đang dùng:

```bash
python --version
python -c "import sys, mini_ml; print(sys.executable); print(mini_ml.__file__)"
```

## Chạy kiểm tra

Chạy tại thư mục gốc của repo, bằng Python của môi trường ảo:

```bash
python -m ruff check .
python -m mypy --strict src
python -m pytest
```

Ruff và mypy đọc cấu hình trong `pyproject.toml`; mypy đã bật chế độ strict.
Nếu pytest báo `collected 0 items` / `no tests ran` và trả mã thoát `5`, repo
chưa có test được thu thập; đây chưa phải kết quả kiểm thử thành công.

Có thể chạy kèm báo cáo coverage khi đã có test:

```bash
python -m pytest --cov=mini_ml --cov-report=term-missing
```
