Những thành phần chức năng được yêu cầu trong Đồ Án:
+ Models (Các Class)
+ Preprocessing (Các Class)
+ Pipeline (Các Class)
+ Metrics (Các hàm)
+ Chia tập Train/Test (Hàm)
+ Cross Valiadation (Hàm)
+ GridSearch (Là một Class)
+ Dữ liệu Iris (dữ liệu có nhãn), Regression (file CSV)

Những chức năng cơ bản của từng thành phần:
_Models:
    +Fit : học theo dữ liệu
    +Predict : Dự đoán theo những gì đã học
    +Set và get các Parameters
    +Lưu và load Model từ file ngoài
_Preprocessing:
    +Fit: học theo dữ liệu 
    +Transform: Biến đổi dữ liệu
_PipeLine: Ghép và điều phối Preprocessing và Models thành 1 quy trình dự đoán hoàn chỉnh
    +Fit: học theo dữ liệu
    +Predict: Dự đoán từ dữ liệu
    +Transform được thực hiện ngầm trong Pipeline.
_Metrics: Các chỉ số đánh giá cơ bản
    +Tính các chỉ số như accuracy, precision, recall, MSE.
_Các hàm chia tập dữ liệu:
    +Chia Train/Test
    +K-fold
_ Cross Validation:
    +Dùng các hàm chia K-fold
    +Đánh giá bằng chỉ số trong Metrics
_GridSearch: Một class nhận vào 1 model, các para điều chỉnh và các metric cần đánh giá
    +Thử mọi tổ hợp siêu tham số; dùng cross-validation và metric để đánh giá từng tổ hợp.
    +Lưu các bộ tham số tốt nhất với từng model trong từng metric
    +Lưu kết quả các bộ tổ hợp đã thử
_Dữ liệu Iris, Regression: Do Khiêm quản lý và quy định
    +Một bộ dữ liệu hợp lệ (CSV) là như thế nào, đọc cái gì.
    +Nhãn trong Iris là chuỗi hay số
    +Dữ liệu không hợp lệ thì sao