# Face Anti-Spoofing

Dự án phân loại ảnh khuôn mặt **thật (real)** và **giả (spoof)** trên bộ dữ liệu LCC-FASD. Dự án gồm ba mô hình Keras: CNN tùy chỉnh, EfficientNet-B0 dùng transfer learning và mô hình đa nhánh kết hợp đặc trưng màu, nhiễu, cạnh và miền tần số FFT.

## Cấu trúc dự án

```text
.
├── models/                  # Định nghĩa các kiến trúc mô hình
├── notebooks/               # Khám phá dữ liệu, huấn luyện và đánh giá
├── scripts/download.py      # Tải và sắp xếp LCC-FASD
├── src/                     # Tiền xử lý ảnh và hàm đánh giá
├── predict.py               # Đánh giá các mô hình đã huấn luyện trên tập test
└── requirements.txt         # Các thư viện Python
```

## Cài đặt

Yêu cầu Python và pip. Tạo môi trường ảo rồi cài các thư viện:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Trên Windows, kích hoạt môi trường bằng `.venv\Scripts\activate`.

## Dữ liệu

Tải bộ dữ liệu LCC-FASD từ Kaggle bằng script:

```bash
python scripts/download.py
```

Script sử dụng `kagglehub` và tạo cấu trúc dữ liệu sau trong thư mục dự án:

```text
datasets/LCC_FASD/
├── train/
│   ├── real/
│   └── spoof/
├── val/
│   ├── real/
│   └── spoof/
└── test/
    ├── real/
    └── spoof/
```

Nếu Kaggle yêu cầu xác thực, hãy thiết lập thông tin đăng nhập Kaggle trên máy trước khi tải dữ liệu.

## Quy trình làm việc

Mở Jupyter Notebook từ thư mục gốc dự án:

```bash
jupyter notebook
```

Các notebook được đánh số theo quy trình:

1. `01_Explore.ipynb` — khám phá dữ liệu.
2. `02_CleanData.ipynb` — làm sạch dữ liệu. Bước này có thể xóa ảnh khỏi các tập dữ liệu, nên hãy xem các ô lệnh trước khi chạy.
3. `03_Optimize.ipynb` — tối ưu siêu tham số.
4. `04_CustomModel.ipynb`, `05_BackboneModel.ipynb`, `06_MultiBranchModel.ipynb` — huấn luyện và đánh giá từng mô hình.
5. `07_Evaluate.ipynb` — tổng hợp kết quả đánh giá.

Các notebook huấn luyện lưu mô hình tốt nhất và ngưỡng phân loại trong `outputs/`. Nhãn được quy ước là `real = 0`, `spoof = 1`; ngưỡng được chọn trên tập validation dựa trên EER.

## Đánh giá bằng script

Sau khi đã có các mô hình và ngưỡng tương ứng trong `outputs/custom-model/`, `outputs/backbone-model/` và `outputs/multibranch-model/`, chạy:

```bash
python predict.py
```

Script in báo cáo phân loại cho từng mô hình. Lưu ý: đường dẫn dữ liệu trong `predict.py` hiện được đặt là `../datasets/LCC_FASD/test` (tính từ thư mục chạy lệnh), trong khi script tải dữ liệu tạo `datasets/LCC_FASD` bên trong dự án. Nếu cần, hãy chỉnh `data_dir` trong `predict.py` để trỏ đến đúng thư mục dữ liệu.
