# Project: Owner-Verified Air-Writing Control System (`AI-and-Application`)
- **Active Focus:** `01_air_writing_character_detection` (`ACTIVE_MODE: CV_ENGINEERING`)
- **Security Level:** `YELLOW`
- **Hardware Roadmap (`When/Where`):** Local PC Webcam (Current Dev) -> NVIDIA Jetson Nano 4GB + STM32 Bluepill (Deployment)

## 1. End-to-End System Flow (Anchor 1)
`[Camera RGB (Flipped)]`
-> `SP1: Air-Writing Character Detection ({9, 0, 2, 4} + Reject)` **[ACTIVE]**
-> `SP2: Owner Face Verification (Cosine Similarity Gate)` *[Deferred]*
-> `SP3: Jetson Nano SPI Master -> STM32 Bluepill PWM` *[Deferred]*

## 2. Boundary I/O Signals (Anchor 2 — `Who`)
- **Input:** Mirror-flipped RGB frame `(H, W, 3), uint8`.
- **SP1 Output Envelope:** `{"digit": str | None, "confidence": float, "state": str, "latency_ms": float, "error": str | None}` where `digit in {"9", "0", "2", "4", None}`.

## 3. Security Guardrails (Anchor 3 — `YELLOW`)
- `.env` and `data/test_protected/` are blocked via `.gitignore` and `FORBIDDEN_PATHS`.
- Branch `main` is protected; all commits require manual human review (`Level 2`).

## 4. Sub-Problem Switchboard & `src/` Map (Anchor 4)
- **Locked Problem Tree:** `discovery/problem_tree.md` (`STATUS: LOCKED`)
- **Active Sub-Project:** `01_air_writing_character_detection/`
  - `src/hand_tracker.py`: Dual-hand MediaPipe Hands (`Writing Hand` #8 + `Clutch Hand` fist/open) + EMA filter.
  - `src/stroke_processor.py`: Multi-stroke accumulator (`PEN_DOWN` / `PEN_UP` / `CHAR_COMMIT`) & coordinate/canvas normalizer.
  - `src/digit_classifier.py`: Isolated digit classifier for `{9, 0, 2, 4}` + noise rejection.
  - `src/main.py`: Real-time webcam loop, visual HUD overlay, and FPS/latency logger.

## 5. Quick Start (`main.py` — Integrated Air-Writing + CNN)
Cài đặt các thư viện cần thiết từ [requirements.txt](requirements.txt):
```bash
pip install -r requirements.txt
```

Chạy chương trình tích hợp [main.py](main.py) (nạp `Air_Writting/src/air_writing.py` và `Digit_detection/models/digit_cnn.pth`):
- **Chế độ thời gian thực (mặc định, cửa sổ 80% màn hình):** Vẽ qua webcam và nhấn `R` để nhận diện ngay.
  ```bash
  python main.py
  ```
  Tùy chọn kích thước cửa sổ:
  ```bash
  python main.py --window fullscreen   # Toàn màn hình
  python main.py --window 80%          # 80% màn hình (mặc định)
  python main.py --window normal       # Kích thước gốc của webcam
  ```
- **Chế độ tuần tự:** Chạy `air_writing.main()` trước (nhấn `R` để lưu ảnh `28x28`, nhấn `Q` để thoát), sau đó tự động nhận diện các ảnh vừa lưu.
  ```bash
  python main.py --mode sequential
  ```
- **Chế độ nhận diện ảnh có sẵn:**
  ```bash
  python main.py --mode detect --input path/to/image_or_folder
  ```

### Điều khiển bàn phím (`realtime` / `sequential`)
- **`W`**: Nhấc / Hạ bút (`PEN_UP` ↔ `PEN_DOWN`)
- **`E`**: Xóa bảng vẽ hiện tại
- **`R`**: Chốt nét, chuẩn hóa `28x28` và nhận diện chữ số (`{0, 2, 4, 9}` hoặc `REJECTED`)
- **`Q`**: Thoát chương trình

## 6. Luồng Camera RTSP độ trễ thấp (`camera_stream.py`)
Module [camera_stream.py](camera_stream.py) thu luồng RTSP đa luồng (tách giải mã + xả burst buffer) để dùng cho Jetson Nano / OpenCV:

1. **Nếu Jetson Nano khác dải mạng với camera (`192.168.1.114`):**
   ```bash
   sudo ip addr add 192.168.1.200/24 dev eth0
   ping -c 2 192.168.1.114
   ```
2. **Đo FPS & độ trễ (không cần màn hình):**
   ```bash
   python camera_stream.py --benchmark 5
   ```
3. **Mở cửa sổ xem trực tiếp (camera bị lắp ngược dùng `--rotate 180`):**
   ```bash
   python camera_stream.py --rotate 180
   ```
   - Tùy chọn hay dùng: `--flip` (lật gương ngang), `--max-width 960` (giảm độ phân giải cho nhẹ trên Jetson 4GB), `--transport udp`.
   - Phím tắt trên cửa sổ: `[Q]`/`ESC` thoát, `[O]` xoay `0° → 90° → 180° → 270°`, `[M]` lật gương, `[H]` ẩn/hiện HUD, `[R]` kết nối lại, `[S]` chụp ảnh.