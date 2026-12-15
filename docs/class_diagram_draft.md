Các thành phần có chức năng chính trong class Diagram:
    + Model Linear Regreesion
    + Preprocessing Standard Scaler
    + PipeLine
Các Ý tưởng cho Class Diagram:
    + 1 Abstract Class chính là BaseEstimator quy định 3 chức năng set_para, get_para và fit
    + 1 Lớp con từ BaseEstimator cho các model quy định thêm chức năng predict
    + 1 Lớp cho từ BaseEstimator cho các Preprocessing quy định chức năng transform
    + 1 Interface do chưa học Mixin cho chức năng fit_transform
    + 1 Typing Protocol từ PipeLine để yêu cầu các hàm cụ thể