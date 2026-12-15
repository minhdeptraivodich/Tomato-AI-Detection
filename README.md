# Tomato AI · Nhận diện cà chua và phân loại độ chín

Dự án có sẵn **2.818 ảnh** và **[mô hình đã huấn luyện](models/tomato.joblib)**. Sau khi cài thư viện, bạn có thể chạy ngay trên ảnh hoặc webcam. Chương trình gán một nhãn cho toàn khung hình, nên đặt một loại quả ở giữa ảnh.

## 1. Tải và cài đặt trên Windows

Mở PowerShell trong thư mục muốn lưu dự án. Các lệnh dưới đây dùng Python 3.13 và Git.

```powershell
git clone undefined tomato_ai
cd tomato_ai
```

Nếu đã tải bằng **Code → Download ZIP**, hãy giải nén và mở PowerShell trong thư mục chứa `tomato.py`. Nếu đã có bản mới trên máy, mở trực tiếp thư mục đó.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chỉ cần cài một lần. Chạy các lệnh sau từ thư mục chứa `tomato.py` để chương trình tìm thấy mô hình mặc định.

## 2. Thử trên ảnh

```powershell
.\.venv\Scripts\python.exe tomato.py --image "data/chin/fr_tomato_ripe_001.jpg"
```

Kết quả dự kiến là `chin`. Để thử ảnh của bạn, thay đường dẫn trong dấu nháy bằng đường dẫn đến ảnh JPG, JPEG, PNG hoặc BMP. Kết quả hiển thị trong PowerShell.

| Nhãn | Ý nghĩa | Số ảnh |
| --- | --- | ---: |
| `chin` | Cà chua chín | 673 |
| `chua_chin` | Cà chua chưa chín | 695 |
| `not_tomato` | Rau củ, quả khác | 1.450 |

## 3. Chạy webcam

```powershell
.\.venv\Scripts\python.exe tomato.py --camera 0
```

Nhãn dự đoán hiện ở góc trên bên trái. Nhấn **Q** hoặc **Esc** trong cửa sổ camera để thoát. Nếu webcam không mở, kiểm tra quyền camera của Windows, đóng ứng dụng đang dùng camera hoặc thử `--camera 1`.

## 4. Huấn luyện lại (tùy chọn)

Thêm ảnh đúng nhãn vào `data/chin`, `data/chua_chin` hoặc `data/not_tomato`. Mỗi lớp cần ít nhất 5 ảnh. Dùng tên tệp riêng để giữ nguyên mô hình đi kèm.

```powershell
.\.venv\Scripts\python.exe tomato.py --train data --model models/tomato_new.joblib
.\.venv\Scripts\python.exe tomato.py --model models/tomato_new.joblib --camera 0
```

Nếu bỏ `--model` khi huấn luyện, chương trình sẽ ghi đè `models/tomato.joblib`. Chỉ nạp tệp Joblib từ nguồn tin cậy. Sau khi huấn luyện, chương trình in precision, recall, F1, accuracy và thời gian xử lý trung bình mỗi ảnh.

Để chạy hai bài kiểm thử bằng ảnh tổng hợp, dùng `.\.venv\Scripts\python.exe -m unittest -v`.

## Phương pháp và nguồn dữ liệu

Bản dựng lại từ báo cáo Thị giác máy tính của Nguyễn Phương Minh và Huỳnh Ngọc Tường Vân.

Nguồn dữ liệu được dẫn trong báo cáo gồm [Ripe and Unripe Tomatoes](https://www.kaggle.com/datasets/sumn2u/riped-and-unriped-tomato-dataset), [Fruit Ripeness](https://www.kaggle.com/datasets/asadullahprl/fruits-ripeness-classification-dataset) và [Fruits and Vegetables](https://www.kaggle.com/datasets/rewa77/dataset-for-vegatables). Kiểm tra nhãn từng thư mục trước khi gom ảnh.

```powershell
python tomato.py --train data
python tomato.py --image "anh_moi.jpg"
python tomato.py --camera 0
```

Thay anh_moi.jpg bằng đường dẫn ảnh của bạn. Nhấn Q hoặc Esc để đóng webcam. Huấn luyện tạo models/tomato.joblib. Chỉ nạp mô hình từ nguồn tin cậy.

## Cách hoạt động

Ảnh được đổi về 224×224 và tăng tương phản bằng CLAHE trên kênh V. SVM đầu dùng HOG trên ảnh biên Sobel và histogram RGB để nhận diện cà chua. SVM thứ hai dùng histogram HSV để phân loại độ chín khi tầng đầu nhận ra cà chua.

Chương trình chia dữ liệu theo tỷ lệ 80/20 có phân tầng, dùng chung tập kiểm thử cho hai bước. GridSearchCV chọn kernel Linear hoặc RBF trên tập huấn luyện. Lưới bao gồm các cặp C và gamma trong báo cáo (1 và 0,01 cho tầng đầu, 10 và 0,002 cho tầng sau). Kích thước ô HOG, histogram 32 khoảng mỗi kênh, seed và phạm vi tìm kiếm là lựa chọn của bản dựng lại.

## Kết quả

Theo báo cáo gốc, tầng nhận diện đạt 94,12% accuracy và recall riêng lớp cà chua đạt 71%. Tầng phân loại độ chín đạt 98,10% accuracy. Hệ thống tích hợp đạt 94,12% với khoảng 1 giây/ảnh. Các số liệu và ảnh dưới đây thuộc báo cáo gốc. Mô hình đi kèm được huấn luyện lại trên bộ ảnh trong kho này.

| Chín | Chưa chín | Quả khác |
| --- | --- | --- |
| ![Chín](assets/ripe.png) | ![Chưa chín](assets/unripe.png) | ![Quả khác](assets/other.png) |
