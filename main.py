"""Main entry point integrating Air-Writing (SP1) with DigitClassifier (CNN).

Supports three modes:
1. ``realtime`` (default): Runs the webcam air-writing loop using helpers from
   ``air_writing.py`` and immediately classifies each committed 28x28 digit
   when pressing [R].
2. ``sequential``: Calls ``air_writing.main()`` directly, then classifies all
   new 28x28 PNG images captured during that session.
3. ``detect``: Classifies an existing 28x28 PNG file or directory of PNGs
   without opening the webcam.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent
AIR_WRITING_PATH = PROJECT_ROOT / "Air_Writting" / "src" / "air_writing.py"
MODEL_SRC_DIR = PROJECT_ROOT / "Digit_detection" / "src"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "Digit_detection" / "models" / "digit_cnn.pth"


def _load_air_writing_module() -> ModuleType:
    """Load 01_air_writing_character_detection/src/air_writing.py dynamically."""
    if not AIR_WRITING_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy air_writing.py tại: {AIR_WRITING_PATH}")
    spec = importlib.util.spec_from_file_location("air_writing", AIR_WRITING_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Không thể nạp module từ: {AIR_WRITING_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from digit_classifier import (  # noqa: E402
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DigitClassifier,
    PredictionResult,
)


def build_sp1_envelope(
    result: PredictionResult | None,
    latency_ms: float,
    state: str,
    error: str | None = None,
) -> dict[str, object]:
    """Format prediction output according to README.md Anchor 2 SP1 envelope."""
    return {
        "digit": result.digit if result is not None else None,
        "confidence": round(result.confidence, 4) if result is not None else 0.0,
        "state": state,
        "latency_ms": round(latency_ms, 2),
        "error": error,
    }


def classify_28x28_image(
    classifier: DigitClassifier,
    img_28: np.ndarray,
) -> tuple[PredictionResult, float]:
    """Run CNN inference on a (28, 28) uint8 grayscale image and return (result, latency_ms)."""
    t0 = time.perf_counter()
    result = classifier.predict_image(img_28)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return result, latency_ms


def classify_paths(
    classifier: DigitClassifier,
    image_paths: Iterable[Path],
) -> list[dict[str, object]]:
    """Classify a sequence of 28x28 PNG files and print their SP1 envelopes."""
    results: list[dict[str, object]] = []
    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            env = build_sp1_envelope(None, 0.0, state="ERROR", error=f"Cannot read {path.name}")
            print(f"[ERROR] {path.name}: {json.dumps(env, ensure_ascii=False)}")
            results.append(env)
            continue

        if img.shape != (28, 28):
            img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

        pred, latency_ms = classify_28x28_image(classifier, img)
        state = "ACCEPTED" if pred.digit is not None else "REJECTED"
        env = build_sp1_envelope(pred, latency_ms, state=state)
        print(
            f"[DETECT] {path.name} -> digit={pred.digit} "
            f"(raw={pred.raw_label}, conf={pred.confidence:.3f}, "
            f"margin={pred.margin:.3f}, {latency_ms:.2f} ms)"
        )
        results.append(env)
    return results


def run_sequential_mode(air_writing: ModuleType, classifier: DigitClassifier) -> None:
    """Run air_writing.main() first, then detect digits on newly captured PNGs."""
    save_dir = Path(air_writing.SAVE_DIR)
    existing_files = set(save_dir.glob("*.png"))

    print("[INFO] Bắt đầu chế độ tuần tự: chạy air_writing.py (nhấn [R] để lưu, [Q] để thoát và nhận diện)...")
    air_writing.main()

    new_files = sorted(set(save_dir.glob("*.png")) - existing_files)
    if not new_files:
        print("[INFO] Không có ảnh mới nào được lưu trong phiên vừa rồi.")
        return

    print(f"\n[INFO] Đang nhận diện {len(new_files)} ảnh mới từ {save_dir}...")
    classify_paths(classifier, new_files)


def configure_display_window(window_name: str, window_mode: str) -> None:
    """Configure OpenCV window size: 'normal', '80%', or 'fullscreen'."""
    if window_mode == "normal":
        return

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if window_mode == "fullscreen":
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        return

    # 80% of primary screen resolution (fallback to 1280x720 if tkinter is unavailable)
    screen_w, screen_h = 1600, 900
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        root.destroy()
    except Exception:
        pass

    cv2.resizeWindow(window_name, int(screen_w * 0.8), int(screen_h * 0.8))


def run_realtime_mode(
    air_writing: ModuleType,
    classifier: DigitClassifier,
    camera_index: int = 0,
    save_captured: bool = True,
    window_mode: str = "80%",
    source: str | None = None,
    rotate: int = 0,
    max_width: int = 1280,
) -> None:
    """Run real-time air-writing loop and classify immediately on [R] commit."""
    air_writing.ensure_hand_model()

    base_options = mp_python.BaseOptions(model_asset_path=air_writing.MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    if source is not None:
        from camera_stream import CameraStream

        cap = CameraStream(
            source=source,
            max_width=max_width if max_width > 0 else None,
            flip_horizontal=False,
            rotate=rotate,
        ).start()
    else:
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[LỖI] Không thể mở Camera/Stream! Kiểm tra lại kết nối camera.")
        detector.close()
        return

    if source is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ret, frame = cap.read()
    if not ret or frame is None:
        print("[LỖI] Không đọc được khung hình từ Webcam.")
        cap.release()
        detector.close()
        return

    H, W = frame.shape[:2]
    max_jump_px = int(np.hypot(W, H) * air_writing.MAX_JUMP_RATIO)
    virtual_canvas = np.zeros((H, W), dtype=np.uint8)

    pen_down = False
    prev_point = None
    smooth_point = None
    last_preview_28 = np.zeros((28, 28), dtype=np.uint8)
    status_msg = "Nhan [W] de HA BUT, ve xong nhan [R] de NHAN DIEN"
    pred_banner = "PRED: --"
    pred_color = (200, 200, 200)
    prev_time = time.time()
    last_timestamp_ms = 0
    window_name = "Air-Writing + CNN Digit Detector"
    configure_display_window(window_name, window_mode)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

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
                air_writing.draw_hand_skeleton(frame, hand_landmarks)

                lm8 = hand_landmarks[8]
                raw_x, raw_y = int(lm8.x * W), int(lm8.y * H)

                if smooth_point is None:
                    smooth_point = (raw_x, raw_y)
                else:
                    sx = int(air_writing.EMA_ALPHA * raw_x + (1 - air_writing.EMA_ALPHA) * smooth_point[0])
                    sy = int(air_writing.EMA_ALPHA * raw_y + (1 - air_writing.EMA_ALPHA) * smooth_point[1])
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
                                thickness=air_writing.BRUSH_THICKNESS,
                                lineType=cv2.LINE_AA,
                            )
                    prev_point = fingertip_px
                else:
                    prev_point = None
            else:
                prev_point = None
                smooth_point = None

            display_frame = frame.copy()
            display_frame[virtual_canvas > 0] = (0, 255, 0)

            if fingertip_px is not None:
                cursor_color = (0, 0, 255) if pen_down else (0, 255, 255)
                cv2.circle(display_frame, fingertip_px, 8, cursor_color, -1)

            now = time.time()
            fps = 1.0 / max(1e-5, now - prev_time)
            prev_time = now

            pen_text = "PEN: DOWN (DANG VIET)" if pen_down else "PEN: UP (NHAC BUT)"
            pen_bg = (0, 0, 200) if pen_down else (90, 90, 90)
            cv2.rectangle(display_frame, (10, 10), (320, 50), pen_bg, -1)
            cv2.putText(display_frame, pen_text, (20, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display_frame, f"FPS: {fps:.1f}", (335, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(display_frame, status_msg, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(display_frame, pred_banner, (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.85, pred_color, 2)

            cv2.putText(
                display_frame,
                "[W]: Nhac/Ha but | [E]: Xoa | [R]: Nhan dien so | [Q]: Thoat",
                (10, H - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            preview_large = cv2.resize(last_preview_28, (112, 112), interpolation=cv2.INTER_NEAREST)
            preview_bgr = cv2.cvtColor(preview_large, cv2.COLOR_GRAY2BGR)
            display_frame[10:122, W - 122 : W - 10] = preview_bgr
            cv2.rectangle(display_frame, (W - 122, 10), (W - 10, 122), (255, 255, 255), 1)
            cv2.putText(display_frame, "28x28 CNN", (W - 115, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            cv2.imshow(window_name, display_frame)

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
                img_28 = air_writing.preprocess_canvas_to_28x28(virtual_canvas)

                if img_28 is None:
                    status_msg = "LOI: Bang trong hoac net qua nho!"
                    pred_banner = "PRED: --"
                    pred_color = (0, 165, 255)
                else:
                    last_preview_28 = img_28
                    if save_captured:
                        filename = Path(air_writing.SAVE_DIR) / f"digit_{int(time.time() * 1000)}.png"
                        cv2.imwrite(str(filename), img_28)

                    pred, latency_ms = classify_28x28_image(classifier, img_28)
                    state = "ACCEPTED" if pred.digit is not None else "REJECTED"
                    envelope = build_sp1_envelope(pred, latency_ms, state=state)
                    print(f"[SP1] {json.dumps(envelope, ensure_ascii=False)}")

                    if pred.digit is not None:
                        pred_banner = f"DIGIT: {pred.digit} ({pred.confidence * 100:.1f}%)"
                        pred_color = (0, 255, 0)
                        status_msg = f"Nhan dien thanh cong so '{pred.digit}' ({latency_ms:.1f} ms)"
                    else:
                        pred_banner = f"REJECTED (raw={pred.raw_label}, {pred.confidence * 100:.1f}%)"
                        pred_color = (0, 0, 255)
                        status_msg = "Tu choi: Khong thuoc {0, 2, 4, 9} hoac do tin cay thap"

                    virtual_canvas.fill(0)
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Chuong trinh tich hop Air-Writing va CNN Digit Detection ({0, 2, 4, 9} + REJECT)."
    )
    parser.add_argument(
        "--mode",
        choices=("realtime", "sequential", "detect"),
        default="realtime",
        help=(
            "realtime: ve qua webcam va nhan dien ngay khi bam [R]; "
            "sequential: goi air_writing.main() truoc roi nhan dien cac anh vua luu; "
            "detect: chi nhan dien anh 28x28 co san."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Duong dan toi file weights .pth cua AirDigitCNN.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help=f"Nguong confidence cho dual-gate (mac dinh: {DEFAULT_CONF_THRESHOLD}).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN_THRESHOLD,
        help=f"Nguong margin top1-top2 cho dual-gate (mac dinh: {DEFAULT_MARGIN_THRESHOLD}).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Chi so webcam (mac dinh: 0).")
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="URL RTSP hoac duong dan video (vd: rtsp://admin:IFPREC@192.168.1.114:554/ch1/main). Neu bo trong se dung --camera.",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Xoay khung hinh (0, 90, 180, 270) khi dung --source.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1280,
        help="Chieu rong toi da khi dung --source (0 = giu nguyen, mac dinh: 1280).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Khong luu file PNG 28x28 xuong o dia trong che do realtime.",
    )
    parser.add_argument(
        "--window",
        choices=("normal", "80%", "fullscreen"),
        default="80%",
        help="Kich thuoc cua so hien thi: normal, 80%% man hinh (mac dinh), hoac fullscreen.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="File PNG hoac thu muc chua PNG dung cho --mode detect (mac dinh: thu muc SAVE_DIR).",
    )
    return parser.parse_args()


def main() -> None:
    """Application entry point."""
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint model tại: {args.checkpoint}")

    air_writing = _load_air_writing_module()
    classifier = DigitClassifier(
        checkpoint_path=args.checkpoint,
        conf_threshold=args.conf,
        margin_threshold=args.margin,
    )
    print(f"[INFO] Đã nạp DigitClassifier từ {args.checkpoint} trên thiết bị {classifier.device}.")

    if args.mode == "realtime":
        run_realtime_mode(
            air_writing=air_writing,
            classifier=classifier,
            camera_index=args.camera,
            save_captured=not args.no_save,
            window_mode=args.window,
            source=args.source,
            rotate=args.rotate,
            max_width=args.max_width,
        )
    elif args.mode == "sequential":
        run_sequential_mode(air_writing=air_writing, classifier=classifier)
    elif args.mode == "detect":
        target = args.input if args.input is not None else Path(air_writing.SAVE_DIR)
        if target.is_file():
            paths = [target]
        elif target.is_dir():
            paths = sorted(target.glob("*.png"))
        else:
            raise FileNotFoundError(f"Đường dẫn đầu vào không tồn tại: {target}")

        if not paths:
            print(f"[INFO] Không tìm thấy file PNG nào trong {target}.")
            return
        classify_paths(classifier, paths)


if __name__ == "__main__":
    main()
