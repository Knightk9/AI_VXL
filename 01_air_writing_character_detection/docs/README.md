# Air-Writing Character Detection (`{0, 2, 4, 9}` + Reject) — Demo V1

Module nhận diện chữ số viết trên không theo thời gian thực qua Webcam sử dụng **Google MediaPipe Tasks (`HandLandmarker`)** và **OpenCV**, điều khiển bằng bàn phím (`Q / W / E / R`) và xuất ảnh chuẩn hóa **28x28 nền đen (lossless PNG)** phục vụ cho mô hình phân loại CNN (thuộc hệ thống *IP Camera $\rightarrow$ NVIDIA Jetson $\rightarrow$ Bluepill STM32*).

---

## 1. Tính năng chính

* **Theo dõi đầu ngón trỏ thời gian thực:** Sử dụng API mới `mp.tasks.vision.HandLandmarker` (tương thích MediaPipe `>= 0.10.30`), tự động tải tệp mô hình `hand_landmarker.task` (~7.5 MB) ở lần chạy đầu tiên.
* **Lọc mượt chuyển động (EMA Smoothing):** Giảm rung tay và tự động ngắt nối nét khi mất dấu bàn tay đột ngột (`MAX_JUMP_RATIO`), tránh tạo vệt thẳng nhiễu.
* **Bảng vẽ ảo 2D độc lập (`virtual_canvas`):** Tách biệt hoàn toàn nét vẽ khỏi phông nền camera, đảm bảo dữ liệu đầu vào sạch cho mạng CNN.
* **Chuẩn hóa chuẩn MNIST (`28x28 PNG`):** Tự động lọc đốm nhiễu bằng `connectedComponentsWithStats`, cắt vùng bao (bounding box), co giãn cạnh dài nhất về `20px` (giữ nguyên tỷ lệ) và căn giữa theo trọng tâm (*Center-of-Mass*) vào khung đen `28x28`.

---

## 2. Cấu trúc thư mục

```text
air_writing_remake/
├── air_writing.py              # Chương trình chính chạy Webcam & giao diện HUD
├── requirements.txt            # Danh sách thư viện Python cần thiết
├── README.md                   # Tài liệu hướng dẫn cài đặt và sử dụng
├── hand_landmarker.task        # (Tự động tải về ở lần chạy đầu tiên)
└── captured_digits_28x28/      # Thư mục lưu các ảnh 28x28 PNG đã chốt bằng phím R
```

---

## 3. Hướng dẫn cài đặt

Yêu cầu **Python 3.9 – 3.12** và Webcam hoạt động bình thường.

Mở Terminal (hoặc Terminal tích hợp trong VS Code bằng tổ hợp phím `` Ctrl + ` ``) tại thư mục dự án và chạy lệnh:

```bash
pip install -r requirements.txt
```

---

## 4. Hướng dẫn chạy & Điều khiển bàn phím

Chạy chương trình bằng lệnh:

```bash
python air_writing.py
```

> **Lưu ý quan trọng:** Khi cửa sổ webcam (`Air-Writing Q/W/E/R Demo`) bật lên, hãy **click chuột trái vào cửa sổ camera** để cửa sổ nhận tín hiệu bàn phím.

| Phím bấm | Trạng thái / Chức năng | Mô tả thao tác |
| :--- | :--- | :--- |
| **`W`** / **`w`** | **Nhấc / Hạ bút** (`PEN_UP` $\leftrightarrow$ `PEN_DOWN`) | Chuyển đổi giữa chế độ vẽ (chấm đỏ) và tạm dừng di chuyển tay (chấm vàng) mà không làm mất nét cũ. Dùng để ngắt nét khi viết số nhiều nét như số **`4`**. |
| **`E`** / **`e`** | **Xóa bảng (Clear)** | Xóa sạch toàn bộ nét vẽ hiện tại trên bảng ảo và đưa bút về trạng thái nhấc (`PEN_UP`). |
| **`R`** / **`r`** | **Giữ lại & Xuất ảnh (Commit)** | Cắt vùng chữ, chuẩn hóa về **28x28 PNG**, hiển thị ở ô xem trước góc trên bên phải, lưu file vào thư mục `captured_digits_28x28/` và làm mới bảng vẽ. |
| **`Q`** / **`q`** | **Thoát chương trình (Quit)** | Giải phóng tài nguyên camera, đóng detector và thoát ứng dụng an toàn. |

---

## 5. Tinh chỉnh tham số (Tùy chọn)

Bạn có thể điều chỉnh các hằng số ở đầu tệp `air_writing.py` tùy theo độ phân giải camera và khoảng cách tay:

* `BRUSH_THICKNESS = 14`: Độ dày nét bút trên bảng vẽ gốc (tăng nếu nét trên ô `28x28` quá mảnh).
* `EMA_ALPHA = 0.6`: Hệ số làm mượt tọa độ ngón trỏ (`0.1` $\rightarrow$ `1.0`; giảm xuống `0.4` nếu tay bị rung nhiều).
* `MAX_JUMP_RATIO = 0.25`: Ngưỡng khoảng cách tối đa giữa 2 khung hình liên tiếp để tự động ngắt nét khi tay di chuyển nhảy cóc.