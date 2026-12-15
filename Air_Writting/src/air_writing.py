import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN, MÔ HÌNH HAND LANDMARKER & BẢNG VẼ
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "captured_digits_28x28")
os.makedirs(SAVE_DIR, exist_ok=True)

MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

BRUSH_THICKNESS = 14    # Độ dày nét vẽ
MAX_JUMP_RATIO = 0.25   # Ngưỡng chống nối vệt thẳng khi mất dấu tay đột ngột
EMA_ALPHA = 0.6         # Hệ số làm mượt rung đầu ngón tay (0.1 -> 1.0)

# 21 khớp nối xương bàn tay chuẩn MediaPipe
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Ngón cái
    (0, 5), (5, 6), (6, 7), (7, 8),          # Ngón trỏ
    (5, 9), (9, 10), (10, 11), (11, 12),     # Ngón giữa
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ngón áp út
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Ngón út & lòng bàn tay
]


def ensure_hand_model():
    """Tự động tải file hand_landmarker.task (~7.5 MB) nếu chưa có trong thư mục."""
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Đang tải mô hình MediaPipe hand_landmarker.task (~7.5 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Tải mô hình hoàn tất!")


def draw_hand_skeleton(frame: np.ndarray, hand_landmarks) -> None:
    """Vẽ 21 điểm khớp và khung xương bàn tay lên khung hình."""
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], (200, 200, 200), 2, cv2.LINE_AA)
    for idx, pt in enumerate(pts):
        color = (0, 255, 255) if idx == 8 else (255, 120, 0)
        cv2.circle(frame, pt, 4, color, -1)


# ==============================================================================
# 2. CHUẨN HÓA NÉT VẼ VỀ ẢNH VUÔNG 28x28 NỀN ĐEN (CHUẨN ĐẦU VÀO CHO CNN)
# ==============================================================================
def preprocess_canvas_to_28x28(canvas_gray: np.ndarray) -> np.ndarray | None:
    """Cắt vùng chữ, scale cạnh dài nhất về 20px, căn trọng tâm vào khung đen 28x28."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(canvas_gray, connectivity=8)
    clean_canvas = np.zeros_like(canvas_gray)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= 30:
            clean_canvas[labels == label_id] = 255

    coords = cv2.findNonZero(clean_canvas)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    if w * h < 100:
        return None

    digit_crop = clean_canvas[y : y + h, x : x + w]

    if w > h:
        new_w = 20
        new_h = max(1, int(round((h / w) * 20)))
    else:
        new_h = 20
        new_w = max(1, int(round((w / h) * 20)))

    resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas_28 = np.zeros((28, 28), dtype=np.uint8)
    pad_x = (28 - new_w) // 2
    pad_y = (28 - new_h) // 2
    canvas_28[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    moments = cv2.moments(canvas_28)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        shift_x = int(round(14.0 - cx))
        shift_y = int(round(14.0 - cy))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas_28 = cv2.warpAffine(canvas_28, M, (28, 28))

    return canvas_28
    # return cv2.GaussianBlur(canvas_28, (3, 3), 0)


# ==============================================================================
# 3. VÒNG LẶP WEBCAM & ĐIỀU KHIỂN PHÍM Q / W / E / R
# ==============================================================================
def main():
    ensure_hand_model()

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[LỖI] Không thể mở Webcam! Kiểm tra lại kết nối camera.")
        detector.close()
        return

    ret, frame = cap.read()
    if not ret or frame is None:
        print("[LỖI] Không đọc được khung hình từ Webcam.")
        cap.release()
        detector.close()
        return

    H, W = frame.shape[:2]
    max_jump_px = int(np.hypot(W, H) * MAX_JUMP_RATIO)
    virtual_canvas = np.zeros((H, W), dtype=np.uint8)

    pen_down = False
    prev_point = None
    smooth_point = None
    last_preview_28 = np.zeros((28, 28), dtype=np.uint8)
    status_msg = "Nhan [W] de HA BUT va bat dau ve"
    prev_time = time.time()
    last_timestamp_ms = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # Lật gương trước khi nhận diện để nét chữ thuận chiều mắt nhìn
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        now_ms = int(time.perf_counter() * 1000)
        timestamp_ms = max(last_timestamp_ms + 1, now_ms)
        last_timestamp_ms = timestamp_ms

        results = detector.detect_for_video(mp_image, timestamp_ms)
        fingertip_px = None

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            draw_hand_skeleton(frame, hand_landmarks)

            # Landmark #8: Đầu ngón trỏ (INDEX_FINGER_TIP)
            lm8 = hand_landmarks[8]
            raw_x, raw_y = int(lm8.x * W), int(lm8.y * H)

            if smooth_point is None:
                smooth_point = (raw_x, raw_y)
            else:
                sx = int(EMA_ALPHA * raw_x + (1 - EMA_ALPHA) * smooth_point[0])
                sy = int(EMA_ALPHA * raw_y + (1 - EMA_ALPHA) * smooth_point[1])
                smooth_point = (sx, sy)

            fingertip_px = smooth_point

            if pen_down:
                if prev_point is not None:
                    dist = np.hypot(fingertip_px[0] - prev_point[0], fingertip_px[1] - prev_point[1])
                    if dist <= max_jump_px:
                        cv2.line(
                            virtual_canvas,
                            prev_point,
                            fingertip_px,
                            255,
                            thickness=BRUSH_THICKNESS,
                            lineType=cv2.LINE_AA,
                        )
                prev_point = fingertip_px
            else:
                prev_point = None
        else:
            prev_point = None
            smooth_point = None

        # Hiển thị nét vẽ xanh lá lên khung hình camera
        display_frame = frame.copy()
        display_frame[virtual_canvas > 0] = (0, 255, 0)

        # Con trỏ đầu ngón trỏ: Đỏ = Đang hạ bút, Vàng = Đang nhấc bút
        if fingertip_px is not None:
            cursor_color = (0, 0, 255) if pen_down else (0, 255, 255)
            cv2.circle(display_frame, fingertip_px, 8, cursor_color, -1)

        # Tính FPS
        now = time.time()
        fps = 1.0 / max(1e-5, now - prev_time)
        prev_time = now

        # Vẽ giao diện trạng thái (HUD)
        pen_text = "PEN: DOWN (DANG VIET)" if pen_down else "PEN: UP (NHAC BUT)"
        pen_bg = (0, 0, 200) if pen_down else (90, 90, 90)
        cv2.rectangle(display_frame, (10, 10), (320, 50), pen_bg, -1)
        cv2.putText(display_frame, pen_text, (20, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (335, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(display_frame, status_msg, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)

        cv2.putText(
            display_frame,
            "[W]: Nhac/Ha but | [E]: Bo | [R]: Giu anh 28x28 | [Q]: Thoat",
            (10, H - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

        # Khung xem trước ảnh 28x28 ở góc trên bên phải
        preview_large = cv2.resize(last_preview_28, (112, 112), interpolation=cv2.INTER_NEAREST)
        preview_bgr = cv2.cvtColor(preview_large, cv2.COLOR_GRAY2BGR)
        display_frame[10:122, W - 122 : W - 10] = preview_bgr
        cv2.rectangle(display_frame, (W - 122, 10), (W - 10, 122), (255, 255, 255), 1)
        cv2.putText(display_frame, "28x28 PNG", (W - 115, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        cv2.imshow("Air-Writing Q/W/E/R Demo", display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("w"), ord("W")):
            pen_down = not pen_down
            prev_point = None
            status_msg = "HA BUT: Dang ve..." if pen_down else "NHAC BUT: Tam dung (giu net cu)"
        elif key in (ord("e"), ord("E")):
            virtual_canvas.fill(0)
            prev_point = None
            pen_down = False
            status_msg = "DA XOA BANG! Nhan [W] de ve lai"
        elif key in (ord("r"), ord("R")):
            pen_down = False
            prev_point = None
            img_28 = preprocess_canvas_to_28x28(virtual_canvas)

            if img_28 is None:
                status_msg = "LOI: Bang trong hoac net qua nho!"
            else:
                last_preview_28 = img_28
                filename = os.path.join(SAVE_DIR, f"digit_{int(time.time() * 1000)}.png")
                cv2.imwrite(filename, img_28)
                status_msg = f"DA LUU: {os.path.basename(filename)} (San sang cho CNN)"
                print(f"[SAVED] {filename}")
                virtual_canvas.fill(0)

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()