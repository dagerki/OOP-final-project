# Data contract cho các bộ chuẩn hóa dữ liệu

Áp dụng cho `StandardScaler` và `MinMaxScaler`. Tài liệu này quy định cách
nhận, kiểm tra và trả dữ liệu khi cài đặt các bộ chuẩn hóa.

## 1. Dữ liệu đầu vào

- `X` là mảng hai chiều có dạng `(n_samples, n_features)`:
  mỗi hàng là một mẫu, mỗi cột là một đặc trưng.
- Nhận `list` hoặc `numpy.ndarray` chuyển được thành số thực.
- Dùng `data_validation().check_array(X)` trong `data_validation.py`
  để kiểm tra và chuyển `X` sang `numpy.ndarray`, kiểu `float64`.
- Không nhận mảng rỗng, dữ liệu phức, `NaN`, vô cực hoặc dữ liệu
  không chuyển được thành số. Mảng một chiều phải được người gọi
  chuyển thành hai chiều trước khi truyền vào.
- Không sửa trực tiếp dữ liệu đầu vào.

## 2. Giao diện chung

| Phương thức | Hành vi | Kết quả trả về |
| --- | --- | --- |
| `fit(X, y=None)` | Kiểm tra `X`, học các thống kê theo từng cột và ghi nhớ số đặc trưng. `y` không được sử dụng. | Chính đối tượng (`self`). |
| `transform(X)` | Kiểm tra `X`, áp dụng thống kê đã học từ `fit`. | Mảng `float64` có cùng hình dạng với `X`. |
| `fit_transform(X, y=None)` | Gọi `fit(X, y)` rồi `transform(X)`. | Mảng đã chuẩn hóa. |

- Gọi `transform` trước `fit` phải báo `ValueError`.
- `X` trong `transform` phải có cùng số cột với dữ liệu đã `fit`;
  khác số cột phải báo `ValueError`. Số hàng có thể khác.
- Gọi `fit` lần nữa thay thế các thống kê của lần trước.
- `transform` chỉ dùng thống kê đã lưu, không tính lại thống kê từ dữ liệu mới.

## 3. StandardScaler

Trong `fit`, tính riêng cho mỗi cột:

- `mean`: trung bình của cột.
- `scale`: độ lệch chuẩn của cột, dùng `ddof=0`.
- Nếu `scale` bằng `0`, thay bằng `1` để tránh chia cho `0`.

Trong `transform`:

```text
X_scaled = (X - mean) / scale
```

Cột hằng trong dữ liệu dùng để `fit` được biến đổi thành `0`.

## 4. MinMaxScaler

Phạm vi chuẩn hóa mặc định là `[0, 1]`. Trong `fit`, tính riêng cho mỗi cột:

- `data_min`: giá trị nhỏ nhất.
- `data_range`: giá trị lớn nhất trừ giá trị nhỏ nhất.
- Nếu `data_range` bằng `0`, dùng mẫu số `1` để tránh chia cho `0`.

Trong `transform`:

```text
X_scaled = (X - data_min) / denominator
```

`denominator` là `data_range` sau khi xử lý giá trị `0` như trên.
Cột hằng trong dữ liệu dùng để `fit` được biến đổi thành `0`.
Dữ liệu mới nằm ngoài khoảng nhỏ nhất và lớn nhất đã học có thể cho kết quả
ngoài `[0, 1]`; không cắt các giá trị này.

## 5. Sử dụng với dữ liệu train/test

Chỉ `fit` trên tập train. Dùng cùng đối tượng để `transform` tập train và
tập test, nhằm tránh dùng thông tin của tập test khi học thống kê.

## 6. Dataset
 - `weatherHistory.csv`: Bộ dữ liệu mô tả thông tin khí hậu của thành phố Szeged, Hungary từ năm 2006 - 2016. Các cột chứa các thông tin: 
  + `Formatted Date` chứa thông tin của ngày, giờ được đo thời tiết theo định dạng `yyy-mm-dd hh:mm:ss.000 +0200`
  + `Summary` chứa thông tin tổng quan thời tiết, gồm `Partly Cloudy`, `Mostly Cloudy` hoặc `Other`
  + `Precip Type` chứa thông tin dạng nước rơi xuống mặt đất, gồm `rain`, `snow`, `other`
  + `Temperature` chứa thông tin nhiệt độ trung bình (độ C) mà máy đo đạc được, định dạng là một số thực (float)
  + `Apparent Temperature` chứa thông tin nhiệt độ trung bình (độ C) mà người cảm nhận được (cộng thêm các yếu tố như tốc độ gió, độ ẩm ...), định dạng là một số thực (float)
  + `Humidity` chứa thông tin độ ẩm, định dạng là một số thực có hai chữ số thập phân
  + `Wind Speed` chứa thông tin tốc độ gió trung bình (km/h), định dạng là một số thực 
  + `Wind Bearing` chứa thông tin hướng gió (degree)
  + `Visibility` chứa thông tin tầm nhìn tối đa của người trong điều kiện thời tiết hiện tại (km), định dạng là một số thực
  + `Loud Cover` bằng 0 ở mọi thời điểm. 
