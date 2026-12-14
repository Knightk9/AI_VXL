#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""camera_stream - Luồng camera RTSP/Webcam/Video độ trễ thấp, mượt mà.

Thiết kế chuyên biệt cho bài toán xử lý khung hình BGR bằng OpenCV / MediaPipe /
CNN / Face Verification (cần mảng NumPy BGR trực tiếp để vẽ đè HUD & nét vẽ):

1. Tách luồng giải mã (background daemon thread) khỏi luồng hiển thị / AI:
   - Luồng nền liên tục `grab()` để xả gói cũ khi TCP đẩy burst nhiều khung.
   - Chỉ gọi `retrieve()` (chuyển YUV -> BGR tốn CPU) đúng ở khung mới nhất sát
     mép thời gian thực, tránh lãng phí băng thông CPU khi xử lý 1080p/4K.
2. Đánh thức tức thì bằng `threading.Condition`:
   - `wait_next_frame(last_seq)` ngủ không tốn CPU và tỉnh ngay tại micro-giây
     khung mới vừa giải mã xong, loại bỏ jitter do polling.
   - `read_latest()` trả về khung mới nhất ngay lập tức trong < 1 µs.
3. Kết nối non-blocking + tự động kết nối lại:
   - Giao diện mở ngay lập tức ở trạng thái `CONNECTING` thay vì treo cứng
     trong lúc bắt tay RTSP.
   - Tự động khôi phục kết nối kèm cơ chế fallback `probesize`/`analyzeduration`.
4. Tương thích hai chiều:
   - API kiểu `cv2.VideoCapture` (`start`, `isOpened`, `read`, `release`) để gắn
     vào `main.py` dễ dàng.
   - API kiểu `phanmem/loi/luong_anh.py` (`moc_khung`, `moi_nhat`, `fresh`,
     `kich_thuoc`, `close`).

Ví dụ chạy xem trực tiếp:
    python camera_stream.py
    python camera_stream.py --flip --max-width 1280
    python camera_stream.py --benchmark 5
    python camera_stream.py --self-test
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_RTSP_URL = "rtsp://admin:IFPREC@192.168.1.114:554/ch1/main"

_RTSP_CRED_RE = re.compile(r"(rtsps?://[^:/@]+:)([^@]+)(@)", re.IGNORECASE)
_FFMPEG_ENV_LOCK = threading.Lock()


def mask_rtsp_url(source: str | int) -> str:
    """Ẩn mật khẩu trong URL RTSP trước khi in log hoặc hiển thị lên HUD."""
    if not isinstance(source, str):
        return str(source)
    return _RTSP_CRED_RE.sub(r"\1***\3", source)


def parse_source(raw: str | int) -> str | int:
    """Chuyển chuỗi số ('0') thành int webcam index, giữ nguyên URL/path."""
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if s.isdigit():
        return int(s)
    return s


def is_network_stream(source: str | int) -> bool:
    """Kiểm tra nguồn có phải luồng mạng hay không."""
    if not isinstance(source, str):
        return False
    return source.lower().startswith(
        ("rtsp://", "rtsps://", "http://", "https://", "udp://", "tcp://")
    )


def is_rtsp_stream(source: str | int) -> bool:
    """Kiểm tra nguồn có phải URL RTSP/RTSPS hay không."""
    if not isinstance(source, str):
        return False
    return source.lower().startswith(("rtsp://", "rtsps://"))


def configure_display_window(window_name: str, window_mode: str) -> None:
    """Cấu hình kích thước cửa sổ OpenCV: 'normal', '80%', hoặc 'fullscreen'."""
    if window_mode == "normal":
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        return

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if window_mode == "fullscreen":
        cv2.setWindowProperty(
            window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )
        return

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


@dataclasses.dataclass(frozen=True)
class FramePacket:
    """Gói khung hình bất biến trao cho luồng UI hoặc luồng AI."""

    ok: bool
    frame: np.ndarray | None
    seq: int
    timestamp: float
    fps: float
    state: str
    error: str | None


@dataclasses.dataclass(frozen=True)
class StreamStats:
    """Thống kê hiệu năng và trạng thái hiện tại của luồng camera."""

    state: str
    backend: str
    fps: float
    decode_ms: float
    frame_age_ms: float
    seq: int
    drained_frames: int
    reconnect_count: int
    native_size: tuple[int, int]
    output_size: tuple[int, int]
    last_error: str | None


class CameraStream:
    """Luồng thu hình BGR đa luồng độ trễ thấp, tự kết nối lại và xả buffer."""

    def __init__(
        self,
        source: str | int = DEFAULT_RTSP_URL,
        *,
        backend: str = "auto",
        transport: str = "tcp",
        max_width: int | None = 1280,
        flip_horizontal: bool = False,
        rotate: int = 0,
        timeout_sec: float = 3.0,
        reconnect_delay: float = 0.8,
        max_reconnect_delay: float = 3.0,
        max_drain: int = 4,
        drain_threshold_sec: float = 0.004,
        loop_file: bool = False,
    ) -> None:
        self.source: str | int = parse_source(source)
        self.masked_source: str = mask_rtsp_url(self.source)
        self.requested_backend: str = backend
        self.backend: str = "cv" if backend == "auto" else backend
        if self.backend not in ("cv", "ffmpeg", "mpv"):
            raise ValueError(
                f"Backend không hợp lệ: {backend!r} (chỉ hỗ trợ auto, cv, ffmpeg, mpv)"
            )
        if transport not in ("tcp", "udp"):
            raise ValueError(f"Transport không hợp lệ: {transport!r} (tcp hoặc udp)")

        self.transport: str = transport
        self.max_width: int | None = (
            int(max_width) if max_width is not None and int(max_width) > 0 else None
        )
        self._flip_horizontal: bool = bool(flip_horizontal)
        if rotate not in (0, 90, 180, 270):
            raise ValueError(f"Góc xoay không hợp lệ: {rotate!r} (chỉ hỗ trợ 0, 90, 180, 270)")
        self._rotate: int = int(rotate)
        self.timeout_sec: float = max(0.5, float(timeout_sec))
        self.reconnect_delay: float = max(0.1, float(reconnect_delay))
        self.max_reconnect_delay: float = max(
            self.reconnect_delay, float(max_reconnect_delay)
        )
        self.max_drain: int = max(0, int(max_drain))
        self.drain_threshold_sec: float = max(0.0, float(drain_threshold_sec))
        self.loop_file: bool = bool(loop_file)

        self._cond = threading.Condition(threading.Lock())
        self._stop_event = threading.Event()
        self._reconnect_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._frame: np.ndarray | None = None
        self._seq: int = 0
        self._ts: float = 0.0
        self._fps: float = 0.0
        self._decode_ms: float = 0.0
        self._state: str = "INIT"
        self._last_error: str | None = None
        self._drained_frames: int = 0
        self._reconnect_count: int = 0
        self._native_size: tuple[int, int] = (0, 0)
        self._output_size: tuple[int, int] = (0, 0)
        self._last_read_seq: int = 0
        self._ts_window: collections.deque[float] = collections.deque(maxlen=25)

    # ---------------------------------------------------------------- vòng đời
    def start(self) -> CameraStream:
        """Khởi chạy luồng nền (trả về ngay, không chặn trong lúc bắt tay RTSP)."""
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop_event.clear()
            self._reconnect_event.clear()
            self._state = "CONNECTING"
            self._last_error = None
            self._thread = threading.Thread(
                target=self._worker_loop,
                name=f"CameraStream-{self.backend}",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        """Dừng luồng nền và giải phóng tài nguyên."""
        self._stop_event.set()
        self._reconnect_event.set()
        with self._cond:
            self._state = "STOPPED"
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def release(self) -> None:
        """Bí danh kiểu `cv2.VideoCapture.release()`."""
        self.stop()

    def close(self) -> None:
        """Bí danh kiểu `luong_anh.close()`."""
        self.stop()

    def isOpened(self) -> bool:
        """Trả về True khi luồng nền đã khởi chạy và chưa bị dừng."""
        return not self._stop_event.is_set() and (
            self._thread is not None and self._thread.is_alive()
        )

    def __enter__(self) -> CameraStream:
        return self.start()

    def __exit__(self, *_args: Any) -> None:
        self.stop()

    # ------------------------------------------------------------ điều khiển động
    def set_flip_horizontal(self, enabled: bool) -> None:
        """Bật/tắt lật gương ngang ngay trong lúc đang chạy."""
        with self._cond:
            self._flip_horizontal = bool(enabled)

    @property
    def flip_horizontal(self) -> bool:
        with self._cond:
            return self._flip_horizontal

    def set_rotate(self, degrees: int) -> None:
        """Đổi góc xoay khung hình (0, 90, 180, 270) ngay trong lúc đang chạy."""
        if degrees not in (0, 90, 180, 270):
            raise ValueError(f"Góc xoay không hợp lệ: {degrees!r} (0, 90, 180, 270)")
        with self._cond:
            self._rotate = int(degrees)

    @property
    def rotate(self) -> int:
        with self._cond:
            return self._rotate

    def request_reconnect(self) -> None:
        """Yêu cầu luồng nền ngắt phiên hiện tại và kết nối lại ngay."""
        self._reconnect_event.set()

    # ------------------------------------------------------------ đọc khung hình
    def read_latest(self, copy: bool = False) -> FramePacket:
        """Lấy khung mới nhất hiện có ngay lập tức (không bao giờ block I/O)."""
        with self._cond:
            frame = self._frame
            if copy and frame is not None:
                frame = frame.copy()
            return FramePacket(
                ok=frame is not None,
                frame=frame,
                seq=self._seq,
                timestamp=self._ts,
                fps=self._fps,
                state=self._state,
                error=self._last_error,
            )

    def wait_next_frame(
        self, last_seq: int, timeout: float = 0.030, copy: bool = False
    ) -> FramePacket:
        """Chờ tối đa `timeout` giây cho đến khi có khung có `seq != last_seq`."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._seq != last_seq or self._stop_event.is_set(),
                timeout=max(0.0, float(timeout)),
            )
            frame = self._frame
            if copy and frame is not None:
                frame = frame.copy()
            return FramePacket(
                ok=frame is not None,
                frame=frame,
                seq=self._seq,
                timestamp=self._ts,
                fps=self._fps,
                state=self._state,
                error=self._last_error,
            )

    def read(self, timeout: float = 2.0) -> tuple[bool, np.ndarray | None]:
        """Tương thích `cv2.VideoCapture.read()`: chờ khung kế tiếp và trả `(ok, frame)`."""
        deadline = time.perf_counter() + max(0.01, float(timeout))
        while not self._stop_event.is_set():
            rem = deadline - time.perf_counter()
            if rem <= 0:
                break
            pkt = self.wait_next_frame(
                self._last_read_seq, timeout=min(rem, 0.05), copy=True
            )
            if pkt.ok and pkt.frame is not None and pkt.seq != self._last_read_seq:
                self._last_read_seq = pkt.seq
                return True, pkt.frame
        return False, None

    def stats(self) -> StreamStats:
        """Trả về thông số hiệu năng hiện tại của luồng."""
        now = time.perf_counter()
        with self._cond:
            age_ms = (now - self._ts) * 1000.0 if self._ts > 0 else 0.0
            return StreamStats(
                state=self._state,
                backend=self.backend,
                fps=self._fps,
                decode_ms=self._decode_ms,
                frame_age_ms=age_ms,
                seq=self._seq,
                drained_frames=self._drained_frames,
                reconnect_count=self._reconnect_count,
                native_size=self._native_size,
                output_size=self._output_size,
                last_error=self._last_error,
            )

    # ---------------------------------------------------- tương thích luong_anh.py
    def moc_khung(self) -> tuple[int, float]:
        """Tương thích `luong_anh.moc_khung()`: trả về `(seq, timestamp)`."""
        with self._cond:
            return self._seq, self._ts

    def moi_nhat(self) -> tuple[np.ndarray | None, int, float]:
        """Tương thích `luong_anh.moi_nhat()`: trả về `(frame_bgr_copy, seq, timestamp)`."""
        pkt = self.read_latest(copy=True)
        return pkt.frame, pkt.seq, pkt.timestamp

    def fresh(self, skip: int = 1, timeout: float = 5.0) -> np.ndarray:
        """Tương thích `luong_anh.fresh()`: đợi qua thêm `skip` khung mới rồi trả ảnh."""
        target_seq = self.moc_khung()[0] + max(1, int(skip))
        deadline = time.perf_counter() + max(0.1, float(timeout))
        while not self._stop_event.is_set():
            rem = deadline - time.perf_counter()
            if rem <= 0:
                break
            pkt = self.wait_next_frame(self.moc_khung()[0], timeout=min(rem, 0.05), copy=True)
            if pkt.ok and pkt.frame is not None and pkt.seq >= target_seq:
                return pkt.frame
        raise TimeoutError(f"Không nhận đủ {skip} khung mới trong {timeout}s")

    def kich_thuoc(self) -> tuple[int, int]:
        """Tương thích `luong_anh.kich_thuoc()`: trả về `(width, height)` đầu ra."""
        with self._cond:
            return self._output_size

    # ------------------------------------------------------- nội bộ & hậu xử lý
    def _set_state(self, state: str, error: str | None = None) -> None:
        with self._cond:
            self._state = state
            if error is not None:
                self._last_error = error
            self._cond.notify_all()

    def _postprocess(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        self._native_size = (w, h)
        if self.max_width is not None and w > self.max_width:
            new_w = self.max_width
            new_h = max(2, int(round(h * new_w / w)))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        with self._cond:
            do_flip = self._flip_horizontal
            rot = self._rotate
        if rot == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rot == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if do_flip:
            frame = cv2.flip(frame, 1)
        return np.ascontiguousarray(frame)

    def _publish_frame(
        self, frame: np.ndarray, decode_ms: float, drained: int = 0
    ) -> None:
        now = time.perf_counter()
        self._ts_window.append(now)
        fps = 0.0
        if len(self._ts_window) >= 2:
            span = self._ts_window[-1] - self._ts_window[0]
            if span > 1e-6:
                fps = (len(self._ts_window) - 1) / span
        h, w = frame.shape[:2]
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._ts = now
            self._fps = fps
            self._decode_ms = decode_ms
            self._drained_frames += drained
            self._output_size = (w, h)
            self._state = "STREAMING"
            self._last_error = None
            self._cond.notify_all()

    def _worker_loop(self) -> None:
        attempt = 0
        delay = self.reconnect_delay

        while not self._stop_event.is_set():
            attempt += 1
            self._reconnect_event.clear()
            self._set_state("CONNECTING" if attempt == 1 else "RECONNECTING")

            try:
                if self.backend == "cv":
                    had_frames, end_reason = self._run_cv_backend(attempt)
                elif self.backend == "ffmpeg":
                    had_frames, end_reason = self._run_ffmpeg_backend(attempt)
                else:
                    had_frames, end_reason = self._run_mpv_backend()
            except Exception as exc:
                had_frames = False
                end_reason = f"{type(exc).__name__}: {exc}"

            if self._stop_event.is_set():
                break

            if end_reason == "EOF":
                self._stop_event.set()
                self._set_state("STOPPED")
                break

            if had_frames:
                delay = self.reconnect_delay

            with self._cond:
                self._reconnect_count += 1
                self._state = "RECONNECTING"
                self._last_error = end_reason or "Mất kết nối luồng"
                self._cond.notify_all()

            if self._reconnect_event.is_set():
                continue

            # Chờ backoff có thể đánh thức ngay khi người dùng bấm Reconnect hoặc Quit
            deadline = time.perf_counter() + delay
            while not self._stop_event.is_set() and not self._reconnect_event.is_set():
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                self._stop_event.wait(timeout=min(rem, 0.05))
            delay = min(self.max_reconnect_delay, delay * 1.4)

    # ------------------------------------------------------------ Backend: cv
    def _build_rtsp_options(self, attempt: int) -> str:
        timeout_us = int(self.timeout_sec * 1_000_000)
        base = (
            f"rtsp_transport;{self.transport}|"
            "fflags;nobuffer+discardcorrupt|"
            "flags;low_delay|"
            "reorder_queue_size;0|"
            "max_delay;0|"
            f"timeout;{timeout_us}"
        )
        # Lượt lẻ thăm dò nhanh; lượt chẵn fallback để không trượt camera có GOP dài
        if attempt % 2 == 1:
            return base + "|avioflags;direct|probesize;1048576|analyzeduration;500000"
        return base

    def _open_cv_capture(self, attempt: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture()
        timeout_ms = int(self.timeout_sec * 1000)
        if is_rtsp_stream(self.source):
            opts = self._build_rtsp_options(attempt)
            with _FFMPEG_ENV_LOCK:
                prev = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opts
                try:
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms)
                    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms)
                    cap.open(self.source, cv2.CAP_FFMPEG)
                finally:
                    if prev is None:
                        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                    else:
                        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev
        elif isinstance(self.source, int):
            cap.open(self.source)
        else:
            cap.open(self.source, cv2.CAP_FFMPEG)

        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        return cap

    def _run_cv_backend(self, attempt: int) -> tuple[bool, str]:
        cap = self._open_cv_capture(attempt)
        if not cap.isOpened():
            cap.release()
            return False, f"Không mở được nguồn {self.masked_source}"

        had_frames = False
        is_net = is_network_stream(self.source)
        is_file = isinstance(self.source, str) and not is_net
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        file_dt = (1.0 / reported_fps) if (is_file and 1.0 <= reported_fps <= 120.0) else (1.0 / 30.0)
        next_file_ts = time.perf_counter()

        try:
            while not self._stop_event.is_set() and not self._reconnect_event.is_set():
                t0 = time.perf_counter()
                ok = cap.grab()
                grab_dt = time.perf_counter() - t0
                if not ok:
                    if is_file:
                        if self.loop_file and cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                            next_file_ts = time.perf_counter()
                            continue
                        return had_frames, "EOF"
                    return had_frames, "Luồng đọc thất bại / mất tín hiệu"

                # Xả burst gói tồn trong socket TCP mà không decode YUV->BGR các khung cũ
                drained = 0
                if is_net and self.max_drain > 0 and grab_dt < self.drain_threshold_sec:
                    for _ in range(self.max_drain):
                        if self._stop_event.is_set() or self._reconnect_event.is_set():
                            break
                        td0 = time.perf_counter()
                        ok_d = cap.grab()
                        td_dt = time.perf_counter() - td0
                        if not ok_d:
                            break
                        drained += 1
                        if td_dt >= self.drain_threshold_sec:
                            break

                t_dec0 = time.perf_counter()
                ok_ret, raw_frame = cap.retrieve()
                if not ok_ret or raw_frame is None:
                    return had_frames, "Giải mã khung hình thất bại"

                processed = self._postprocess(raw_frame)
                decode_ms = (time.perf_counter() - t_dec0) * 1000.0
                self._publish_frame(processed, decode_ms=decode_ms, drained=drained)
                had_frames = True

                if is_file:
                    next_file_ts += file_dt
                    rem = next_file_ts - time.perf_counter()
                    if rem > 0:
                        self._stop_event.wait(timeout=rem)
                    elif rem < -0.2:
                        next_file_ts = time.perf_counter()

            return had_frames, "Tái kết nối theo yêu cầu"
        finally:
            cap.release()

    # -------------------------------------------------------- Backend: ffmpeg
    def _run_ffmpeg_backend(self, attempt: int) -> tuple[bool, str]:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(
                "Không tìm thấy binary `ffmpeg` trong PATH. Cài ffmpeg hoặc dùng --backend cv."
            )

        if self._native_size == (0, 0):
            probe = self._open_cv_capture(attempt)
            if not probe.isOpened():
                probe.release()
                return False, f"Không thăm dò được kích thước luồng {self.masked_source}"
            w0 = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h0 = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            probe.release()
            if w0 <= 0 or h0 <= 0:
                return False, "Không xác định được độ phân giải khung hình"
            self._native_size = (w0, h0)

        w0, h0 = self._native_size
        out_w = min(w0, self.max_width) if self.max_width else w0
        out_h = max(2, int(round(h0 * out_w / w0)) & ~1)
        frame_bytes = out_w * out_h * 3

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "nobuffer+discardcorrupt",
            "-flags",
            "low_delay",
        ]
        if is_rtsp_stream(self.source):
            cmd += [
                "-rtsp_transport",
                self.transport,
                "-timeout",
                str(int(self.timeout_sec * 1_000_000)),
            ]
        if attempt % 2 == 1:
            cmd += ["-probesize", "1048576", "-analyzeduration", "500000"]
        cmd += ["-i", str(self.source), "-an", "-sn"]
        if (out_w, out_h) != (w0, h0):
            cmd += ["-vf", f"scale={out_w}:{out_h}:flags=fast_bilinear"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 2
        )
        had_frames = False
        try:
            assert proc.stdout is not None
            while not self._stop_event.is_set() and not self._reconnect_event.is_set():
                t_dec0 = time.perf_counter()
                buf = proc.stdout.read(frame_bytes)
                if len(buf) != frame_bytes:
                    return had_frames, "Tiến trình ffmpeg đóng luồng"
                raw = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3))
                with self._cond:
                    do_flip = self._flip_horizontal
                frame = cv2.flip(raw, 1) if do_flip else raw.copy()
                decode_ms = (time.perf_counter() - t_dec0) * 1000.0
                self._publish_frame(frame, decode_ms=decode_ms)
                had_frames = True
            return had_frames, "Tái kết nối theo yêu cầu"
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                proc.kill()

    # ----------------------------------------------------------- Backend: mpv
    def _run_mpv_backend(self) -> tuple[bool, str]:
        try:
            import mpv
        except Exception as exc:
            raise RuntimeError(
                f"Không nạp được python-mpv/libmpv ({exc}). "
                "Trên Ubuntu: `sudo apt install mpv` rồi `pip install python-mpv`."
            ) from exc

        kwargs: dict[str, Any] = {
            "profile": "low-latency",
            "vo": "null",
            "hwdec": "no",
            "untimed": True,
            "video_latency_hacks": True,
            "cache": "no",
            "demuxer_lavf_o": "fflags=nobuffer,flags=low_delay,reorder_queue_size=0",
            "demuxer_lavf_analyzeduration": 0.1,
            "osc": False,
            "input_default_bindings": False,
            "keep_open": "no",
        }
        if is_rtsp_stream(self.source):
            kwargs["rtsp_transport"] = self.transport
        if self.max_width is not None:
            kwargs["vf"] = f"scale='min(iw,{self.max_width})':-2"

        player = mpv.MPV(**kwargs)
        had_frames = False
        prev_pos = None
        last_change = time.perf_counter()

        try:
            player.play(str(self.source))
            while not self._stop_event.is_set() and not self._reconnect_event.is_set():
                try:
                    pos = player.time_pos
                except Exception:
                    pos = None
                now = time.perf_counter()
                if pos is not None and pos != prev_pos:
                    prev_pos = pos
                    last_change = now
                    t_dec0 = time.perf_counter()
                    try:
                        shot = player.screenshot_raw(includes="video")
                    except Exception:
                        shot = None
                    if shot is not None:
                        rgb = np.asarray(shot)
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        h, w = bgr.shape[:2]
                        if self._native_size == (0, 0):
                            self._native_size = (w, h)
                        with self._cond:
                            do_flip = self._flip_horizontal
                        if do_flip:
                            bgr = cv2.flip(bgr, 1)
                        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
                        self._publish_frame(np.ascontiguousarray(bgr), decode_ms=decode_ms)
                        had_frames = True
                elif now - last_change > self.timeout_sec + 1.5:
                    return had_frames, "Quá thời gian chờ khung mới từ mpv"
                self._stop_event.wait(timeout=0.004)
            return had_frames, "Tái kết nối theo yêu cầu"
        finally:
            try:
                player.terminate()
            except Exception:
                pass


# ===================================================================== Viewer
def _draw_status_canvas(
    masked_url: str, stats: StreamStats, elapsed_sec: float, width: int = 1280, height: int = 720
) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (22, 22, 26)
    color = (0, 210, 255) if stats.state == "CONNECTING" else (60, 140, 255)
    cv2.putText(
        canvas,
        f"CAMERA STREAM: {stats.state}",
        (48, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Source: {masked_url}  ({stats.backend})",
        (48, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Elapsed: {elapsed_sec:.1f}s | Reconnects: {stats.reconnect_count}",
        (48, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (170, 170, 170),
        1,
        cv2.LINE_AA,
    )
    if stats.last_error:
        cv2.putText(
            canvas,
            f"Detail: {stats.last_error[:90]}",
            (48, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (110, 110, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        "[Q/ESC]: Thoat | [R]: Ket noi lai ngay",
        (48, height - 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _draw_hud(
    frame: np.ndarray,
    stats: StreamStats,
    ui_fps: float,
    transport: str,
    flipped: bool,
) -> None:
    h, w = frame.shape[:2]
    is_live = stats.state == "STREAMING"
    badge_bg = (30, 140, 40) if is_live else (0, 120, 230)
    badge_txt = "LIVE" if is_live else stats.state

    # Thanh nền bán trong suốt phía trên
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (min(w - 10, 760), 92), (18, 18, 22), -1)
    cv2.rectangle(overlay, (10, h - 42), (min(w - 10, 740), h - 10), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0.0, frame)

    cv2.rectangle(frame, (18, 18), (168, 52), badge_bg, -1)
    cv2.putText(
        frame, badge_txt, (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
    )

    nw, nh = stats.native_size
    ow, oh = stats.output_size
    res_txt = f"{nw}x{nh}" if (nw, nh) == (ow, oh) else f"{nw}x{nh}->{ow}x{oh}"
    line1 = (
        f"Cam FPS: {stats.fps:5.1f} | UI FPS: {ui_fps:5.1f} | "
        f"Age: {stats.frame_age_ms:4.1f}ms | Dec: {stats.decode_ms:4.1f}ms"
    )
    line2 = (
        f"Res: {res_txt} | {stats.backend}/{transport} | "
        f"Drained: {stats.drained_frames} | Mirror: {'ON' if flipped else 'OFF'}"
    )
    cv2.putText(
        frame, line1, (182, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 255, 235), 1, cv2.LINE_AA
    )
    cv2.putText(
        frame, line2, (18, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (205, 220, 240), 1, cv2.LINE_AA
    )
    cv2.putText(
        frame,
        "[Q]: Thoat | [M]: Lat guong | [O]: Xoay | [H]: An/Hien HUD | [R]: Ket noi lai | [S]: Chup anh",
        (18, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )


def run_viewer(
    stream: CameraStream, window_mode: str = "80%", snapshot_dir: Path | None = None
) -> None:
    """Mở cửa sổ xem luồng camera trực tiếp, mượt và không block khi kết nối."""
    win_name = f"Camera Stream ({stream.masked_source})"
    configure_display_window(win_name, window_mode)
    stream.start()

    show_hud = True
    last_seq = 0
    ui_ts: collections.deque[float] = collections.deque(maxlen=30)
    last_status_draw = 0.0
    t_start = time.perf_counter()
    snap_root = snapshot_dir or (Path(__file__).resolve().parent / "snapshots")

    try:
        while True:
            pkt = stream.wait_next_frame(last_seq, timeout=0.030, copy=False)
            now = time.perf_counter()
            stats = stream.stats()

            if pkt.ok and pkt.frame is not None and pkt.seq != last_seq:
                last_seq = pkt.seq
                ui_ts.append(now)
                ui_fps = (
                    (len(ui_ts) - 1) / max(1e-6, ui_ts[-1] - ui_ts[0])
                    if len(ui_ts) >= 2
                    else 0.0
                )
                display = pkt.frame.copy()
                if show_hud:
                    _draw_hud(
                        display,
                        stats=stats,
                        ui_fps=ui_fps,
                        transport=stream.transport,
                        flipped=stream.flip_horizontal,
                    )
                cv2.imshow(win_name, display)
            elif pkt.frame is None and (now - last_status_draw) >= 0.10:
                last_status_draw = now
                canvas = _draw_status_canvas(
                    stream.masked_source, stats, elapsed_sec=now - t_start
                )
                cv2.imshow(win_name, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("h"), ord("H")):
                show_hud = not show_hud
            elif key in (ord("m"), ord("M")):
                stream.set_flip_horizontal(not stream.flip_horizontal)
            elif key in (ord("o"), ord("O")):
                stream.set_rotate((stream.rotate + 90) % 360)
            elif key in (ord("r"), ord("R")):
                stream.request_reconnect()
            elif key in (ord("s"), ord("S")):
                snap = stream.read_latest(copy=True)
                if snap.ok and snap.frame is not None:
                    snap_root.mkdir(parents=True, exist_ok=True)
                    out_path = snap_root / f"frame_{int(time.time() * 1000)}.png"
                    cv2.imwrite(str(out_path), snap.frame)
                    print(f"[SNAPSHOT] Đã lưu: {out_path}")

            # Nếu người dùng bấm nút X đóng cửa sổ
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stream.stop()
        cv2.destroyAllWindows()


# ============================================================ Benchmark & Test
def run_benchmark(stream: CameraStream, duration_sec: float) -> int:
    """Chạy không cửa sổ trong `duration_sec` giây để đo FPS thật và độ ổn định."""
    print(f"[BENCHMARK] Nguồn: {stream.masked_source} | backend={stream.backend}/{stream.transport}")
    t0 = time.perf_counter()
    stream.start()
    intervals_ms: list[float] = []
    last_seq = 0
    first_frame_ms: float | None = None
    last_t: float | None = None

    try:
        while time.perf_counter() - t0 < duration_sec:
            pkt = stream.wait_next_frame(last_seq, timeout=0.05, copy=False)
            if pkt.ok and pkt.seq != last_seq:
                last_seq = pkt.seq
                now = pkt.timestamp
                if first_frame_ms is None:
                    first_frame_ms = (now - t0) * 1000.0
                if last_t is not None:
                    intervals_ms.append((now - last_t) * 1000.0)
                last_t = now
    finally:
        st = stream.stats()
        stream.stop()

    print(
        f"[BENCHMARK] Trạng thái cuối: {st.state} | Số khung: {st.seq} | "
        f"Native: {st.native_size} -> Out: {st.output_size}"
    )
    if first_frame_ms is not None and intervals_ms:
        arr = np.array(intervals_ms, dtype=np.float64)
        print(
            f"[BENCHMARK] Khung đầu: {first_frame_ms:.1f} ms | "
            f"FPS: {st.fps:.2f} | Decode TB: {st.decode_ms:.2f} ms | "
            f"Độ trễ giữa khung median/p95: {np.median(arr):.1f}/{np.percentile(arr, 95):.1f} ms | "
            f"Drained: {st.drained_frames}"
        )
    else:
        print(
            f"[BENCHMARK] Chưa nhận được khung hình (reconnects={st.reconnect_count}, "
            f"lỗi={st.last_error})"
        )
    return 0


def run_self_test() -> int:
    """Kiểm thử tự động không cần camera thật."""
    # 1. Kiểm tra che mật khẩu RTSP
    masked = mask_rtsp_url(DEFAULT_RTSP_URL)
    assert masked == "rtsp://admin:***@192.168.1.114:554/ch1/main", f"Mask sai: {masked}"
    assert "IFPREC" not in masked
    print("[SELF-TEST 1/3] mask_rtsp_url OK:", masked)

    # 2. Tạo video giả lập 1920x1080 @ 30fps để kiểm tra decode, resize, flip, wait_next_frame & API
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        video_path = tmp_path / "synthetic_1080p.mp4"
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080)
        )
        if not writer.isOpened():
            video_path = tmp_path / "synthetic_1080p.avi"
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (1920, 1080)
            )
        assert writer.isOpened(), "Không tạo được VideoWriter để kiểm thử"
        for i in range(45):
            img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            cv2.putText(img, f"F{i}", (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 255, 0), 6)
            writer.write(img)
        writer.release()

        stream = CameraStream(
            str(video_path),
            backend="cv",
            max_width=1280,
            flip_horizontal=True,
            loop_file=True,
        ).start()
        try:
            seqs = []
            last_seq = 0
            deadline = time.perf_counter() + 4.0
            while len(seqs) < 10 and time.perf_counter() < deadline:
                pkt = stream.wait_next_frame(last_seq, timeout=0.2, copy=False)
                if pkt.ok and pkt.frame is not None and pkt.seq != last_seq:
                    assert pkt.frame.shape == (720, 1280, 3), f"Sai shape: {pkt.frame.shape}"
                    seqs.append(pkt.seq)
                    last_seq = pkt.seq
            assert len(seqs) == 10 and seqs == sorted(seqs) and len(set(seqs)) == 10

            ok_r, frame_r = stream.read(timeout=1.0)
            assert ok_r and frame_r is not None and frame_r.shape == (720, 1280, 3)

            seq_m, ts_m = stream.moc_khung()
            fr_m, seq_m2, ts_m2 = stream.moi_nhat()
            assert seq_m >= 10 and seq_m2 >= seq_m and ts_m2 >= ts_m > 0
            assert fr_m is not None and fr_m.shape == (720, 1280, 3)
            assert stream.kich_thuoc() == (1280, 720)
        finally:
            stream.stop()
        print("[SELF-TEST 2/3] Synthetic 1080p->720p stream & API aliases OK")

    # 3. Kiểm tra kết nối cổng RTSP đóng: start() non-blocking, trạng thái RECONNECTING, stop() nhanh
    t0 = time.perf_counter()
    dead = CameraStream(
        "rtsp://admin:SECRET@127.0.0.1:59999/test",
        backend="cv",
        timeout_sec=1.0,
        reconnect_delay=0.3,
    ).start()
    start_ms = (time.perf_counter() - t0) * 1000.0
    assert start_ms < 100.0, f"start() bị block quá lâu: {start_ms:.1f} ms"
    assert "SECRET" not in dead.masked_source

    deadline = time.perf_counter() + 2.5
    while time.perf_counter() < deadline:
        st = dead.stats()
        if st.state == "RECONNECTING" and st.reconnect_count >= 1:
            break
        time.sleep(0.05)
    st = dead.stats()
    assert st.state == "RECONNECTING" and st.last_error, f"Trạng thái lỗi sai: {st}"

    t_stop = time.perf_counter()
    dead.stop(timeout=2.0)
    stop_dt = time.perf_counter() - t_stop
    assert not dead.isOpened() and stop_dt < 2.0, f"stop() chậm hoặc chưa dừng: {stop_dt:.2f}s"
    print(f"[SELF-TEST 3/3] Non-blocking RTSP reconnect & clean stop OK (start={start_ms:.1f}ms)")
    print("[SELF-TEST] ALL PASSED")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Luồng camera RTSP/Webcam/Video độ trễ thấp, mượt mà."
    )
    parser.add_argument(
        "--url",
        "--source",
        dest="source",
        default=DEFAULT_RTSP_URL,
        help="URL RTSP, chỉ số webcam (vd: 0), hoặc đường dẫn file video.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cv", "ffmpeg", "mpv"),
        default="auto",
        help="Backend giải mã luồng (mặc định: auto -> cv).",
    )
    parser.add_argument(
        "--transport",
        choices=("tcp", "udp"),
        default="tcp",
        help="Giao thức vận chuyển RTSP (mặc định: tcp).",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1280,
        help="Thu gọn chiều rộng tối đa về mức này để mượt hơn (0 = giữ nguyên độ phân giải gốc).",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Lật gương ngang (giống chế độ Air-Writing).",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Xoay khung hình theo chiều kim đồng hồ: 0, 90, 180 (lật ngược), 270.",
    )
    parser.add_argument(
        "--window",
        choices=("normal", "80%", "fullscreen"),
        default="80%",
        help="Kích thước cửa sổ hiển thị (mặc định: 80%%).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3.0,
        help="Thời gian chờ socket RTSP (giây, mặc định: 3.0).",
    )
    parser.add_argument(
        "--benchmark",
        type=float,
        default=0.0,
        help="Nếu > 0: chạy không cửa sổ trong N giây để đo FPS và jitter.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Chạy bộ kiểm thử tự động không cần camera thật.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    stream = CameraStream(
        source=args.source,
        backend=args.backend,
        transport=args.transport,
        max_width=args.max_width if args.max_width > 0 else None,
        flip_horizontal=args.flip,
        rotate=args.rotate,
        timeout_sec=args.timeout,
    )
    if args.benchmark > 0:
        return run_benchmark(stream, duration_sec=args.benchmark)

    run_viewer(stream, window_mode=args.window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
