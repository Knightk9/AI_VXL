# Luồng lấy và sử dụng tín hiệu từ Camera (`phanmem/`)

Tài liệu này mô tả chi tiết các hướng logic mà phần mềm **PandoramaPTZ** (`phanmem/`) sử dụng để kết nối, lấy luồng hình ảnh RTSP, đồng bộ độ trễ đường ống và phối hợp điều khiển PTZ với camera Dahua.

---

## 1. Cấu hình kết nối & Khởi tạo URL RTSP

- **Tệp nguồn:** `phanmem/loi/dieu_khien.py`
- **Thông số mặc định:**
  - `HOST = "192.168.110.108"`
  - `HTTP_PORT = 80` (dùng cho RPC2 điều khiển PTZ)
  - `RTSP_PORT = 554` (dùng cho luồng video)
  - `CHANNEL = 1`
  - `USER = "admin"`, `PASSWORD = "hanet123"`
  - `STREAM_TEN = {0: "main 4K", 1: "sub D1"}` (`SUBTYPE = 1` mặc định)
- **Hàm tạo URL (`make_url(subtype)`):**
  ```text
  rtsp://{USER}:{PASSWORD}@{HOST}:{RTSP_PORT}/cam/realmonitor?channel={CHANNEL}&subtype={subtype}
  ```
  - `subtype=0`: Luồng chính 4K (độ phân giải cao, dùng khi cần quét focus/thu ảnh chi tiết như `quet_focus_dct.py`, `thu_dataset.py` nếu chỉ định, nhưng tốn băng thông và thời gian lấy khung lâu hơn).
  - `subtype=1`: Luồng phụ D1 (~12.5–15 fps, nhẹ, độ trễ đường hình `mpv` ~295ms, lấy `screenshot_raw` ~17ms thay vì ~99ms trên 4K) — dùng làm đầu vào chính cho hiển thị mặc định và suy luận mô hình CNN.

---

## 2. Hai hướng lấy luồng video theo mục đích sử dụng

### Hướng A: Hiển thị trực tiếp lên giao diện (Zero-copy trên GPU)
- **Tệp nguồn:** `phanmem/giao_dien/ung_dung.py` (`_start_player`)
- **Cơ chế:**
  1. Lấy handle cửa sổ Tkinter (`wid = int(self.video.winfo_id())`) sau khi `update()`.
  2. Khởi tạo `mpv.MPV` nhúng thẳng vào `wid`:
     - `vo="gpu"`, `hwdec="auto-safe"` (giải mã phần cứng và vẽ thẳng ra màn hình, không đi qua CPU/RAM).
     - Tối ưu độ trễ thấp: `profile="low-latency"`, `untimed=True`, `video_latency_hacks=True`, `cache="no"`, `rtsp_transport="tcp"`.
     - Tùy chọn FFmpeg demuxer: `demuxer_lavf_o="fflags=nobuffer,flags=low_delay,reorder_queue_size=0"`, `demuxer_lavf_analyzeduration=0.1`.
     - Trên Wayland (`tuy_chon_nen()`), ép `gpu_context="x11egl"` để `mpv` không bung cửa sổ riêng mà vẽ đúng vào khung Tk.
     - Vô hiệu hóa `window_dragging=False` để sự kiện kéo chuột chọn ROI hoạt động qua event loop của `mpv`.
  3. Gọi `self.player.play(make_url(self.subtype))`.

### Hướng B: Lấy khung ảnh (NumPy BGR) về CPU/RAM để xử lý / suy luận
- **Tệp nguồn:** `phanmem/loi/luong_anh.py` (`mo_luong(kieu, url, transport="tcp")`)
- **Nơi sử dụng:** `LayNetCNN` (`mo_hinh/lay_net_cnn.py`), `cua_so_zoom_net.py`, `zoom_kem_net.py`, `quet_focus_dct.py`, `leo_doi.py`, `hieu_chinh_zoom.py`, `danh_gia_phien_ban.py`, `thu_dataset.py`, `thu_khi_zoom.py`.
- Cung cấp 3 backend chung một giao diện (`moc_khung()`, `moi_nhat()`, `fresh()`, `kich_thuoc()`, `close()`):

1. **`"mpv"` (`LuongMPV` — mặc định cho chạy thực tế & lấy nét CNN):**
   - Khởi tạo một instance `mpv.MPV` chạy ngầm không xuất màn hình (`vo="null"`, `hwdec="no"`, `profile="low-latency"`, `untimed=True`, `video_latency_hacks=True`, `cache="no"`, `rtsp_transport=transport`, `demuxer_lavf_o="fflags=nobuffer,flags=low_delay,reorder_queue_size=0"`, `demuxer_lavf_analyzeduration=0.1`).
   - Lý do chọn thay cho OpenCV: độ trễ đường ống chỉ ~271–284ms so với ~1218–1267ms của OpenCV/FFMPEG trên cùng luồng RTSP.
   - Luồng nền `_loop()` poll thuộc tính `self.p.time_pos` mỗi `nhip=0.004s` (do `video-pts` không tồn tại khi `vo=null` và `estimated-frame-number` bằng 0 trên RTSP). Mỗi lần `time_pos` đổi (một chu kỳ khung: ~40ms ở 4K, ~80ms ở D1), tăng bộ đếm `_n` và ghi mốc thời gian `_t = time.perf_counter()`.
   - Khi gọi `moi_nhat()`, gọi `self.p.screenshot_raw(includes="video")` để chụp buffer khung hiện tại trong RAM rồi chuyển RGB → BGR qua `cv2.cvtColor`.

2. **`"cv"` (`LuongCV(..., xa=True)`):**
   - Thiết lập `OPENCV_FFMPEG_CAPTURE_OPTIONS = "rtsp_transport;{transport}|fflags;nobuffer|flags;low_delay|reorder_queue_size;0|max_delay;0"` và mở `cv2.VideoCapture(url, cv2.CAP_FFMPEG)` (`CAP_PROP_BUFFERSIZE = 1`).
   - Luồng nền `_loop()` liên tục gọi `cap.grab()` để xả hàng đợi, chỉ gọi `cap.retrieve()` khi `moi_nhat()` bật cờ `_xin` (đồng bộ qua `threading.Event`).

3. **`"cv-doc"` (`LuongCV(..., xa=False)`):**
   - Luồng nền gọi `cap.read()` liên tục mọi khung hình và lưu tham chiếu khung mới nhất để `moi_nhat()` sao chép ra ngay.

---

## 3. Đồng bộ khung hình với độ trễ đường ống & Điều khiển camera

1. **Điều khiển & Đọc trạng thái camera (`ZoomRPC` — `phanmem/loi/dieu_khien.py`):**
   - Đăng nhập qua HTTP `/RPC2_Login` (challenge-response MD5/Basic), lấy `object` từ `ptz.factory.instance` và duy trì phiên qua luồng nền `_keepalive_loop` (`global.keepAlive`).
   - Tách **2 HTTP Session riêng**:
     - `self.http`: gửi lệnh điều khiển PTZ (`ptz.start`, `ptz.stop`, `PositionABS`, `configManager.setTemporaryConfig`).
     - `self.http_poll`: đọc trạng thái (`ptz.getStatus` -> `PTZFocusHD`, `ZoomValue`) ở chế độ `background=True` để không bị xếp hàng sau các lệnh điều khiển.

2. **Tránh đọc khung cũ trong đường ống video:**
   - **Suy luận một ảnh (`LayNetCNN.doan` trong `mo_hinh/lay_net_cnn.py`):**
     - Lưu mốc `moc = time.perf_counter()`, đợi `moc_khung()[1] >= moc + self.tre` (mặc định `tre=0.40s` cho D1) rồi mới gọi `moi_nhat()[0]`. Điều này bảo đảm khung nhận được đã được chụp **sau** thời điểm ra lệnh, không phải khung tồn trong pipeline.
     - Đọc đồng thời `ZoomValue` và `PTZFocusHD` qua RPC để đưa vào `doan_tu_khung()`.
     - Có thể truyền `luong=...` dùng chung một luồng đã mở sẵn để các phiên bản mô hình khác nhau đánh giá trên cùng một khung ảnh và không mở trùng nhiều kết nối RTSP tới substream D1.
   - **Quét rời rạc (`sweep_record.py`, `quet_focus_dct.py`):**
     - Không chỉ đếm `skip` khung vì khung mới về tới vẫn có thể là ảnh chụp từ ~1.2s trước (với OpenCV); phải chờ đủ thời gian ổn định (`settle`) hoặc dùng `cho_yen()` (đo `mean|diff|` ảnh xám thu nhỏ trong `luong_anh.py`) trước khi lấy khung.
   - **Zoom song song với lấy nét (`zoom_kem_net.py`, `cua_so_zoom_net.py`):**
     - Zoom di chuyển bằng `PositionABS` (vì `ptz.start` bị hủy chéo giữa trục zoom và trục focus).
     - Trong khi zoom chạy, vòng lặp lấy khung chờ đủ chu kỳ trễ đường hình (`MayAnh.khung()`), ước lượng `delta` focus và cập nhật biến `dich` dùng chung cho vòng điều khiển trục focus chạy ở nhịp độc lập (~25ms).
