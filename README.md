# Nhận diện cà chua và phân loại độ chín

Bản dựng lại từ báo cáo Thị giác máy tính của Nguyễn Phương Minh và Huỳnh Ngọc Tường Vân. Chương trình phân loại toàn bộ ảnh, phù hợp khi chỉ có một loại quả ở giữa khung hình.

## Cài đặt và chạy

Đã kiểm tra với Python 3.13 trên Windows. Chạy trong thư mục tomato_ai.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
```

Chuẩn bị ít nhất 5 ảnh riêng biệt mỗi lớp trong ba thư mục dưới đây. Nên dùng nhiều ảnh đa dạng và loại ảnh trùng trước khi chia tập.

- data/chin/ chứa cà chua chín
- data/chua_chin/ chứa cà chua chưa chín
- data/not_tomato/ chứa rau củ quả khác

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

## Kết quả từ báo cáo gốc, trang PDF 15–21

Tầng nhận diện đạt 94,12% accuracy và recall riêng lớp cà chua đạt 71%. Tầng phân loại độ chín đạt 98,10% accuracy. Hệ thống tích hợp đạt 94,12% với khoảng 1 giây/ảnh. Các ảnh dưới đây được trích từ báo cáo.

| Chín | Chưa chín | Quả khác |
| --- | --- | --- |
| ![Chín](assets/ripe.png) | ![Chưa chín](assets/unripe.png) | ![Quả khác](assets/other.png) |

Bản dựng lại chưa có dữ liệu hay trọng số gốc. Hai bài kiểm thử dùng ảnh tổng hợp để kiểm tra logic. Khi huấn luyện, chương trình in precision, recall, F1, accuracy và thời gian tiền xử lý cộng suy luận trung bình, loại trừ đọc ảnh từ đĩa.
