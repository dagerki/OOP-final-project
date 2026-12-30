class MLError(Exception):
    """Ngoại lệ cơ sở cho toàn bộ các lỗi trong thư viện mini_ml."""

class NotFittedError(MLError, ValueError):
    """Ngoại lệ khi thực hiện biến đổi hoặc dự đoán trước khi huấn luyện."""

class DataValidationError(MLError, ValueError):
    """Ngoại lệ khi dữ liệu đầu vào X, y sai yêu cầu."""

class InvalidParameterError(MLError, ValueError):
    """Ngoại lệ khi tham số không hợp lệ."""

class PersistenceError(MLError):
    """Ngoại lệ khi lưu và tải mô hình từ file JSON bị lỗi định dạng."""