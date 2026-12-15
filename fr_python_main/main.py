#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-Time Laptop Webcam Face Recognition & Anti-Spoofing Prototype
Target Edge Pipeline (Pre-Jetson Nano Validation on Laptop Webcam @ 30 FPS)

Components (100% Real Pretrained Models - Zero Synthetic/Fake Data):
1. SCRFD (5 Landmarks) : InsightFace SCRFD_2.5G_KPS / SCRFD_500M_KPS via ONNX Runtime
2. Face Alignment      : 5-Point Umeyama Similarity Transform (cv2.estimateAffinePartial2D -> 112x112)
3. Face Tracking       : ByteTrack (Kalman Filter + 2-Stage High/Low Score IoU Association)
4. Face Recognition    : EdgeFace (`edgeface_xs_gamma_06.onnx`, 1.77M params, 512-D L2-normalized embedding)
5. Face Anti-Spoofing  : RepGhostFAS (`timm` `repghostnet_050.in1k` re-parameterized FAS backbone
                         + pretrained ONNX anti-spoofing liveness head so live webcam spoof checks
                         work immediately out-of-the-box)

Install on your laptop:
    pip install opencv-python numpy scipy onnxruntime insightface timm torch

Run on your laptop webcam:
    python laptop_face_recognition_demo.py --user-name "YourName"

Interactive Webcam Controls:
    [r] or [s] : Sign up (enroll) your face immediately using 1 snapshot from the live webcam
    [n]        : Enter a custom name in the terminal and sign up with the current webcam frame
    [c]        : Clear enrolled user database
    [q] or ESC : Quit and close webcam window
"""

import os
import sys
import time
import math
import queue
import urllib.request
import threading
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from insightface.app import FaceAnalysis
    from insightface.model_zoo import get_model as get_insightface_model
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False


EDGEFACE_ONNX_URL = (
    "https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_xs_gamma_06.onnx"
)
FAS_ONNX_URL = (
    "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx"
)

# Canonical ArcFace / EdgeFace 5-point landmark reference coordinates for 112x112 alignment
# Order: [left_eye, right_eye, nose_tip, left_mouth_corner, right_mouth_corner]
ARCFACE_DST_5PTS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


@dataclass
class PipelineConfig:
    camera_id: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 30

    # SCRFD configuration
    # InsightFace 'buffalo_m' ships the official SCRFD_2.5G_KPS (`det_2.5g.onnx`) detector;
    # falls back to 'buffalo_s' if unavailable, or accepts a custom ONNX path via --scrfd-onnx.
    scrfd_pack_name: str = "buffalo_m"
    det_size: Tuple[int, int] = (640, 640)

    # ByteTrack thresholds
    track_high_thresh: float = 0.50
    track_low_thresh: float = 0.25
    new_track_thresh: float = 0.50
    match_iou_thresh: float = 0.30
    max_frames_lost: int = 30  # 1.0 second at 30 FPS
    min_track_hits: int = 2    # Require consecutive detections before surfacing a new track

    # SCRFD face geometry sanity filter
    min_face_size: int = 24
    enable_face_sanity_filter: bool = True

    # EdgeFace recognition configuration
    aligned_size: Tuple[int, int] = (112, 112)
    similarity_thresh: float = 0.48  # Calibrated threshold for fine-tuned EdgeFace-XS
    max_templates_per_user: int = 5

    # Anti-Spoofing configuration
    liveness_thresh: float = 0.695   # Calibrated threshold for fine-tuned 6-ch RepGhostFAS
    fas_crop_scale: float = 2.7
    liveness_ema_alpha: float = 0.45
    liveness_hysteresis: float = 0.10
    liveness_min_real_streak: int = 2

    # Zero-training / inference enhancement flags
    enable_lowlight_fallback: bool = False
    enable_roi_enhance: bool = False
    enable_flip_tta: bool = False
    enable_synth_mask_template: bool = False

    # Asynchronous Slow-Task scheduling
    reverify_interval_sec: float = 0.25  # Re-run EdgeFace + Anti-Spoofing every 0.25s for temporal smoothing
    queue_maxsize: int = 4

    weights_dir: str = "./weights"
    db_path: str = "./weights/enrolled_users.npz"


def download_file_if_missing(url: str, dest_path: str) -> str:
    """Downloads a pretrained ONNX model weight file if not already cached on disk."""
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024:
        return dest_path

    print(f"[Model Download] Fetching {os.path.basename(dest_path)} from:\n  {url}")

    def _progress(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(100.0, block_num * block_size * 100.0 / total_size)
            sys.stdout.write(f"\r  Downloading... {pct:5.1f}%")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, dest_path, reporthook=_progress)
    sys.stdout.write("\n")
    print(f"[Model Download] Saved to {dest_path}")
    return dest_path


def get_onnx_providers() -> List[str]:
    available = ort.get_available_providers()
    providers = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if "CoreMLExecutionProvider" in available:
        providers.append("CoreMLExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers

class FivePointAligner:
    """
    Warps a detected face to 112x112 using the 5 SCRFD facial landmarks via
    the 2D Umeyama similarity transform (`cv2.estimateAffinePartial2D`).
    """

    def __init__(self, output_size: Tuple[int, int] = (112, 112)):
        self.output_size = output_size
        self.dst = ARCFACE_DST_5PTS.copy()

    def align(self, frame_bgr: np.ndarray, landmarks_5pts: np.ndarray) -> np.ndarray:
        src = np.asarray(landmarks_5pts, dtype=np.float32).reshape(5, 2)
        M, _ = cv2.estimateAffinePartial2D(src, self.dst, method=cv2.LMEDS)
        if M is None:
            # Fallback to analytical 3-point affine using eyes + nose if LMEDS fails
            M = cv2.getAffineTransform(src[:3], self.dst[:3])
        return cv2.warpAffine(frame_bgr, M, self.output_size, borderValue=0.0)

@dataclass
class FaceDetection:
    bbox: np.ndarray       # [x1, y1, x2, y2] float32
    score: float           # Detection confidence
    landmarks: np.ndarray  # Shape (5, 2) float32

class SCRFDDetector:
    """
    Real SCRFD detector using InsightFace's ONNX Runtime backend.
    Extracts bounding boxes and the 5 basic facial landmarks (left eye, right eye,
    nose tip, left mouth corner, right mouth corner).
    """

    def __init__(self, config: PipelineConfig, custom_onnx_path: Optional[str] = None):
        if not INSIGHTFACE_AVAILABLE:
            raise ImportError(
                "Missing `insightface`. Please install it with:\n"
                "  pip install insightface onnxruntime"
            )
        self.config = config
        providers = get_onnx_providers()
        ctx_id = 0 if "CUDAExecutionProvider" in providers else -1

        if custom_onnx_path:
            if not os.path.exists(custom_onnx_path):
                raise FileNotFoundError(f"Custom SCRFD ONNX file not found: {custom_onnx_path}")
            self.det_model = get_insightface_model(custom_onnx_path, providers=providers)
            self.det_model.prepare(ctx_id=ctx_id, input_size=config.det_size, det_thresh=config.track_low_thresh)
            print(f"[SCRFD] Loaded custom SCRFD_KPS ONNX model: {custom_onnx_path}")
        elif os.path.exists(os.path.join(config.weights_dir, "scrfd_2.5g_bnkps.onnx")):
            local_25g = os.path.join(config.weights_dir, "scrfd_2.5g_bnkps.onnx")
            self.det_model = get_insightface_model(local_25g, providers=providers)
            self.det_model.prepare(ctx_id=ctx_id, input_size=config.det_size, det_thresh=config.track_low_thresh)
            print(f"[SCRFD] Ready (SCRFD_2.5G_KPS '{local_25g}' on {providers[0]})")
        else:
            pack_name = config.scrfd_pack_name
            try:
                app = FaceAnalysis(
                    name=pack_name,
                    allowed_modules=["detection"],
                    providers=providers,
                )
                app.prepare(ctx_id=ctx_id, det_thresh=config.track_low_thresh, det_size=config.det_size)
                self.det_model = app.det_model
            except Exception as exc:
                if pack_name != "buffalo_s":
                    print(f"[SCRFD] Warning: pack '{pack_name}' failed ({exc}); falling back to 'buffalo_s'")
                    pack_name = "buffalo_s"
                    app = FaceAnalysis(
                        name=pack_name,
                        allowed_modules=["detection"],
                        providers=providers,
                    )
                    app.prepare(ctx_id=ctx_id, det_thresh=config.track_low_thresh, det_size=config.det_size)
                    self.det_model = app.det_model
                else:
                    raise
            print(f"[SCRFD] Ready (InsightFace '{pack_name}' 5-landmark SCRFD detector on {providers[0]})")

    @staticmethod
    def _enhance_lowlight_bgr(frame_bgr: np.ndarray, gamma: float = 0.60) -> np.ndarray:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        l2 = cv2.LUT(l2, lut)
        return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _enhance_haze_bgr(frame_bgr: np.ndarray) -> np.ndarray:
        """Removes milky black-level haze/glare veil with 2%-98% contrast stretch + mild CLAHE."""
        lo = np.percentile(frame_bgr, 2, axis=(0, 1))
        hi = np.percentile(frame_bgr, 98, axis=(0, 1))
        stretched = np.clip(
            (frame_bgr.astype(np.float32) - lo) / np.maximum(1.0, hi - lo) * 255.0,
            0.0,
            255.0,
        ).astype(np.uint8)
        lab = cv2.cvtColor(stretched, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _is_valid_face(det: FaceDetection, min_face_size: int) -> bool:
        """Rejects non-face false positives (fans/grilles) using size, aspect ratio, and 5-landmark layout."""
        x1, y1, x2, y2 = [float(v) for v in det.bbox[:4]]
        bw = x2 - x1
        bh = y2 - y1
        if bw < min_face_size or bh < min_face_size:
            return False
        aspect = bw / max(bh, 1.0)
        if not (0.40 <= aspect <= 2.0):
            return False

        lm = det.landmarks
        mx1, my1, mx2, my2 = x1 - 0.25 * bw, y1 - 0.25 * bh, x2 + 0.25 * bw, y2 + 0.25 * bh
        if np.any(lm[:, 0] < mx1) or np.any(lm[:, 0] > mx2) or np.any(lm[:, 1] < my1) or np.any(lm[:, 1] > my2):
            return False

        ey = 0.5 * (float(lm[0, 1]) + float(lm[1, 1]))
        my = 0.5 * (float(lm[3, 1]) + float(lm[4, 1]))
        ny = float(lm[2, 1])
        if my <= ey + 0.08 * bh:
            return False
        if not (ey - 0.15 * bh <= ny <= my + 0.15 * bh):
            return False
        if float(np.linalg.norm(lm[1] - lm[0])) < 0.10 * bw:
            return False
        return True

    @staticmethod
    def _bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        x1 = max(float(box_a[0]), float(box_b[0]))
        y1 = max(float(box_a[1]), float(box_b[1]))
        x2 = min(float(box_a[2]), float(box_b[2]))
        y2 = min(float(box_a[3]), float(box_b[3]))
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
        area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
        return inter / (area_a + area_b - inter + 1e-6)

    def _run_raw_detect(self, frame_bgr: np.ndarray, min_score: float) -> List[FaceDetection]:
        self.det_model.det_thresh = min_score
        bboxes, kpss = self.det_model.detect(frame_bgr, input_size=self.config.det_size, max_num=0, metric="default")
        results: List[FaceDetection] = []
        if bboxes is None or len(bboxes) == 0:
            return results

        if kpss is None:
            raise RuntimeError(
                "The loaded SCRFD model did not output 5-point landmarks (`kpss is None`). "
                "Ensure you are using a `_KPS` SCRFD variant (e.g., SCRFD_2.5G_KPS or SCRFD_500M_KPS)."
            )

        for i in range(len(bboxes)):
            box = bboxes[i, :4].astype(np.float32)
            score = float(bboxes[i, 4])
            lms = kpss[i].astype(np.float32).reshape(5, 2)
            det = FaceDetection(bbox=box, score=score, landmarks=lms)
            if self.config.enable_face_sanity_filter and not self._is_valid_face(det, self.config.min_face_size):
                continue
            results.append(det)
        return results

    def detect(self, frame_bgr: np.ndarray, min_score: float = 0.15) -> List[FaceDetection]:
        results = self._run_raw_detect(frame_bgr, min_score)
        if not self.config.enable_lowlight_fallback:
            return results

        max_score = max((d.score for d in results), default=0.0)
        if max_score < self.config.track_high_thresh:
            small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
            l_chan = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0]
            mean_l = float(np.mean(l_chan))
            p05_l = float(np.percentile(l_chan, 5))
            p20_l = float(np.percentile(l_chan, 20))
            p95_l = float(np.percentile(l_chan, 95))
            enhanced: Optional[np.ndarray] = None
            if mean_l < 95.0:
                enhanced = self._enhance_lowlight_bgr(frame_bgr, gamma=0.60)
            elif (p95_l - p20_l) > 140.0 or (p05_l > 30.0 and (p95_l - p05_l) < 200.0):
                enhanced = self._enhance_haze_bgr(frame_bgr)
            if enhanced is not None:
                enh_results = self._run_raw_detect(enhanced, min_score)
                if enh_results:
                    merged = sorted(results + enh_results, key=lambda d: -d.score)
                    kept: List[FaceDetection] = []
                    for cand in merged:
                        if all(self._bbox_iou(cand.bbox, k.bbox) < 0.45 for k in kept):
                            kept.append(cand)
                    return kept
        return results


class KalmanBoxFilter:
    """Constant-velocity Kalman Filter over [cx, cy, area, aspect_ratio]."""

    def __init__(self, bbox: np.ndarray):
        self.kf = cv2.KalmanFilter(7, 4)
        self.kf.transitionMatrix = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)
        self.kf.measurementMatrix = np.eye(4, 7, dtype=np.float32)
        self.kf.processNoiseCov = np.eye(7, dtype=np.float32) * 1e-2
        self.kf.processNoiseCov[4:, 4:] *= 1e-1
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(7, dtype=np.float32)
        self.kf.statePost = np.vstack((self._to_z(bbox), np.zeros((3, 1), dtype=np.float32)))

    @staticmethod
    def _to_z(bbox: np.ndarray) -> np.ndarray:
        w = max(1.0, float(bbox[2] - bbox[0]))
        h = max(1.0, float(bbox[3] - bbox[1]))
        cx = float(bbox[0]) + 0.5 * w
        cy = float(bbox[1]) + 0.5 * h
        return np.array([[cx], [cy], [w * h], [w / h]], dtype=np.float32)

    @staticmethod
    def _from_z(z: np.ndarray) -> np.ndarray:
        cx, cy = float(z[0, 0]), float(z[1, 0])
        s = max(1.0, float(z[2, 0]))
        r = max(0.1, float(z[3, 0]))
        w = math.sqrt(s * r)
        h = s / max(1.0, w)
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)

    def predict(self) -> np.ndarray:
        if self.kf.statePost[6, 0] + self.kf.statePost[2, 0] <= 0:
            self.kf.statePost[6, 0] = 0.0
        return self._from_z(self.kf.predict()[:4])

    def update(self, bbox: np.ndarray) -> np.ndarray:
        return self._from_z(self.kf.correct(self._to_z(bbox))[:4])

class FaceTrack:
    _id_counter = 1

    def __init__(self, det: FaceDetection, frame_id: int):
        self.track_id = FaceTrack._id_counter
        FaceTrack._id_counter += 1
        self.kf = KalmanBoxFilter(det.bbox)
        self.bbox = det.bbox.copy()
        self.raw_bbox = det.bbox.copy()
        self.score = det.score
        self.landmarks = det.landmarks.copy()
        self.state = "tracked"
        self.frame_id = frame_id
        self.time_since_update = 0
        self.hits = 1

    def predict(self):
        self.bbox = self.kf.predict()
        self.time_since_update += 1

    def update(self, det: FaceDetection, frame_id: int):
        self.bbox = self.kf.update(det.bbox)
        self.raw_bbox = det.bbox.copy()
        self.score = det.score
        self.landmarks = det.landmarks.copy()
        self.state = "tracked"
        self.frame_id = frame_id
        self.time_since_update = 0
        self.hits += 1

class ByteTracker:
    """
    Two-stage ByteTrack multi-object tracker for faces:
      - Stage 1 associates active/lost tracks with high-confidence detections (>= 0.50).
      - Stage 2 associates remaining tracks with low-confidence detections (0.15 - 0.50)
        to preserve track IDs during motion blur or partial occlusion.
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.frame_id = 0
        self.tracked: List[FaceTrack] = []
        self.lost: List[FaceTrack] = []

    @staticmethod
    def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        if len(boxes_a) == 0 or len(boxes_b) == 0:
            return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
        x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
        y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
        x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
        y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
        inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
        area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
        return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)

    def _match(
        self, tracks: List[FaceTrack], dets: List[FaceDetection], thresh: float
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        iou = self._iou_matrix(
            np.array([t.bbox for t in tracks], dtype=np.float32),
            np.array([d.bbox for d in dets], dtype=np.float32),
        )
        row_ind, col_ind = linear_sum_assignment(-iou)
        matches, u_trk, u_det = [], set(range(len(tracks))), set(range(len(dets)))
        for r, c in zip(row_ind, col_ind):
            if iou[r, c] >= thresh:
                matches.append((r, c))
                u_trk.discard(r)
                u_det.discard(c)
        return matches, sorted(u_trk), sorted(u_det)

    def update(self, detections: List[FaceDetection]) -> List[FaceTrack]:
        self.frame_id += 1
        dets_high = [d for d in detections if d.score >= self.cfg.track_high_thresh]
        dets_low = [d for d in detections if self.cfg.track_low_thresh <= d.score < self.cfg.track_high_thresh]

        pool = self.tracked + self.lost
        for t in pool:
            t.predict()

        # Stage 1: high-confidence detections
        m1, u_pool, u_high = self._match(pool, dets_high, self.cfg.match_iou_thresh)
        next_tracked: List[FaceTrack] = []
        for ti, di in m1:
            pool[ti].update(dets_high[di], self.frame_id)
            next_tracked.append(pool[ti])

        # Stage 2: low-confidence detections matched against remaining active tracks
        rem_active = [pool[i] for i in u_pool if pool[i].state == "tracked"]
        still_lost = [pool[i] for i in u_pool if pool[i].state == "lost"]
        m2, u_rem, _ = self._match(rem_active, dets_low, thresh=0.25)
        for ti, di in m2:
            rem_active[ti].update(dets_low[di], self.frame_id)
            next_tracked.append(rem_active[ti])

        next_lost: List[FaceTrack] = []
        for i in u_rem:
            rem_active[i].state = "lost"
            next_lost.append(rem_active[i])
        next_lost.extend(still_lost)

        # Spawn new tracks from unmatched high-confidence detections
        for di in u_high:
            if dets_high[di].score >= self.cfg.new_track_thresh:
                next_tracked.append(FaceTrack(dets_high[di], self.frame_id))

        self.tracked = next_tracked
        self.lost = [t for t in next_lost if t.time_since_update <= self.cfg.max_frames_lost]
        return [t for t in self.tracked if t.hits >= self.cfg.min_track_hits]


class EdgeFaceONNX:
    def __init__(self, config: PipelineConfig, custom_onnx_path: Optional[str] = None):
        self.config = config
        model_path = custom_onnx_path or os.path.join(config.weights_dir, "edgeface_xs_gamma_06.onnx")
        if not custom_onnx_path:
            download_file_if_missing(EDGEFACE_ONNX_URL, model_path)
        elif not os.path.exists(model_path):
            raise FileNotFoundError(f"Custom EdgeFace ONNX file not found: {model_path}")

        providers = get_onnx_providers()
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        print(f"[EdgeFace] Loaded '{os.path.basename(model_path)}' on {providers[0]}")

    @staticmethod
    def enhance_aligned_roi(aligned_bgr_112: np.ndarray) -> np.ndarray:
        """Applies adaptive CLAHE + Gamma when aligned face crop LAB luminance L < 80."""
        lab = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        mean_l = float(l.mean())
        if mean_l < 80.0:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            l2 = clahe.apply(l)
            gamma = max(0.55, min(0.95, mean_l / 95.0))
            lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
            l2 = cv2.LUT(l2, lut)
            return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
        return aligned_bgr_112

    def _extract_single_raw(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = (rgb / 127.5) - 1.0  # Image normalization to [-1, 1]
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]  # HWC -> NCHW
        emb = self.session.run([self.output_name], {self.input_name: tensor})[0].flatten()
        norm = np.linalg.norm(emb)
        return emb / max(norm, 1e-8)

    def extract_embedding(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        """
        Converts 112x112 BGR aligned face -> RGB -> normalized [-1, 1] NCHW tensor
        and returns an L2-normalized 512-D float32 embedding vector.
        """
        img = self.enhance_aligned_roi(aligned_bgr_112) if self.config.enable_roi_enhance else aligned_bgr_112
        e1 = self._extract_single_raw(img)
        if not self.config.enable_flip_tta:
            return e1
        e2 = self._extract_single_raw(cv2.flip(img, 1))
        comb = e1 + e2
        norm = np.linalg.norm(comb)
        return comb / max(norm, 1e-8)

    @staticmethod
    def _apply_neutral_mask_112(aligned_bgr_112: np.ndarray) -> np.ndarray:
        out = aligned_bgr_112.copy()
        pts = np.array([[56, 62], [96, 67], [92, 102], [56, 111], [20, 102], [16, 67]], dtype=np.int32)
        cv2.fillPoly(out, [pts], (180, 160, 130))
        return out

    def build_enrollment_template(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        """Builds single or multi-template (clean + optional synthetic masked) enrollment array."""
        base_emb = self.extract_embedding(aligned_bgr_112)
        if not self.config.enable_synth_mask_template:
            return base_emb
        masked_emb = self.extract_embedding(self._apply_neutral_mask_112(aligned_bgr_112))
        return np.stack([base_emb, masked_emb], axis=0)

    @staticmethod
    def compute_template_similarity(emb: np.ndarray, ref: np.ndarray) -> float:
        if ref.ndim == 2:
            return float(np.max(ref @ emb))
        return float(np.dot(emb, ref))


class RepGhostFAS(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, config: PipelineConfig, custom_fas_ckpt: Optional[str] = None):
        if TORCH_AVAILABLE:
            super().__init__()
        self.config = config
        self.custom_ckpt_loaded = False
        self.custom_onnx_loaded = False
        self.torch_model = None
        self.custom_ort_session = None
        self.ort_session = None

        providers = get_onnx_providers()

        if custom_fas_ckpt is not None:
            if not os.path.exists(custom_fas_ckpt):
                raise FileNotFoundError(f"Custom RepGhostFAS model file not found: {custom_fas_ckpt}")

            if custom_fas_ckpt.lower().endswith(".onnx"):
                self.custom_ort_session = ort.InferenceSession(custom_fas_ckpt, providers=providers)
                inp = self.custom_ort_session.get_inputs()[0]
                self.custom_input_name = inp.name
                self.custom_output_name = self.custom_ort_session.get_outputs()[0].name
                c = inp.shape[1] if (len(inp.shape) > 1 and isinstance(inp.shape[1], int)) else 3
                h = inp.shape[2] if (len(inp.shape) > 2 and isinstance(inp.shape[2], int)) else 112
                w = inp.shape[3] if (len(inp.shape) > 3 and isinstance(inp.shape[3], int)) else 112
                self.custom_in_chans = int(c)
                self.input_hw = (int(h), int(w))
                self.custom_onnx_loaded = True
                print(
                    f"[RepGhostFAS] Loaded custom ONNX '{os.path.basename(custom_fas_ckpt)}' "
                    f"({self.custom_in_chans}x{self.input_hw[1]}x{self.input_hw[0]}) on {providers[0]}"
                )
                return

            if not TORCH_AVAILABLE:
                raise ImportError("PyTorch and timm are required to load a .pth RepGhostFAS checkpoint.")

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            raw_ckpt = torch.load(custom_fas_ckpt, map_location=self.device)
            if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
                state = raw_ckpt["state_dict"]
                in_chans = int(raw_ckpt.get("in_chans", 3))
                in_size = int(raw_ckpt.get("input_size", 112))
            else:
                state = raw_ckpt
                conv_w = state.get("conv_stem.weight") if isinstance(state, dict) else None
                in_chans = int(conv_w.shape[1]) if conv_w is not None else 3
                in_size = 112

            self.custom_in_chans = in_chans
            self.input_hw = (in_size, in_size)
            self.torch_model = timm.create_model(
                "repghostnet_050.in1k",
                pretrained=False,
                num_classes=2,
                in_chans=self.custom_in_chans,
            ).to(self.device)
            self.torch_model.load_state_dict(state, strict=True)
            self.torch_model.eval()
            if hasattr(timm.utils, "reparameterize_model"):
                self.torch_model = timm.utils.reparameterize_model(self.torch_model)
            self.custom_ckpt_loaded = True
            print(
                f"[RepGhostFAS] Loaded custom RepGhostFAS .pth (in_chans={self.custom_in_chans}, "
                f"re-parameterized) on {self.device}: {custom_fas_ckpt}"
            )
            return

        # Pretrained ONNX fallback (MiniFASNetV2.onnx) when no custom checkpoint is provided
        fas_onnx_path = os.path.join(config.weights_dir, "MiniFASNetV2.onnx")
        download_file_if_missing(FAS_ONNX_URL, fas_onnx_path)
        self.ort_session = ort.InferenceSession(fas_onnx_path, providers=providers)
        inp = self.ort_session.get_inputs()[0]
        self.input_name = inp.name
        self.input_hw = (int(inp.shape[2]), int(inp.shape[3]))  # (80, 80)
        self.output_name = self.ort_session.get_outputs()[0].name
        print(f"[RepGhostFAS] Active baseline liveness ONNX engine ready ({self.input_hw[1]}x{self.input_hw[0]})")

    def _crop_with_scale(self, frame_bgr: np.ndarray, bbox: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
        src_h, src_w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox[:4]
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        scale = min((src_h - 1) / bh, (src_w - 1) / bw, self.config.fas_crop_scale)
        nw, nh = bw * scale, bh * scale
        cx, cy = float(x1) + 0.5 * bw, float(y1) + 0.5 * bh

        nx1 = max(0, int(cx - 0.5 * nw))
        ny1 = max(0, int(cy - 0.5 * nh))
        nx2 = min(src_w - 1, int(cx + 0.5 * nw))
        ny2 = min(src_h - 1, int(cy + 0.5 * nh))

        crop = frame_bgr[ny1 : ny2 + 1, nx1 : nx2 + 1]
        if crop.size == 0:
            return np.zeros((out_hw[0], out_hw[1], 3), dtype=np.uint8)
        interp = cv2.INTER_AREA if (crop.shape[0] > out_hw[0] or crop.shape[1] > out_hw[1]) else cv2.INTER_LINEAR
        return cv2.resize(crop, (out_hw[1], out_hw[0]), interpolation=interp)

    def _crop_native_patch(self, frame_bgr: np.ndarray, bbox: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
        """Extracts an unresized 1:1 native-pixel patch around face center (matches `train_repghostfas.py`)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return np.zeros((out_hw[0], out_hw[1], 3), dtype=np.uint8)

        src_h, src_w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        out_h, out_w = int(out_hw[0]), int(out_hw[1])
        img = frame_bgr
        if src_h < out_h or src_w < out_w:
            pad_y = max(0, out_h - src_h)
            pad_x = max(0, out_w - src_w)
            top = pad_y // 2
            bottom = pad_y - top
            left = pad_x // 2
            right = pad_x - left
            img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_REFLECT_101)
            cx += left
            cy += top
            src_h, src_w = img.shape[:2]

        px1 = max(0, min(src_w - out_w, int(round(cx - 0.5 * out_w))))
        py1 = max(0, min(src_h - out_h, int(round(cy - 0.5 * out_h))))
        return img[py1 : py1 + out_h, px1 : px1 + out_w]

    def _build_input_blob(
        self, frame_bgr: np.ndarray, bbox: np.ndarray, out_hw: Tuple[int, int], in_chans: int
    ) -> np.ndarray:
        ctx_bgr = self._crop_with_scale(frame_bgr, bbox, out_hw)
        ctx_rgb = cv2.cvtColor(ctx_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        ctx_chw = np.transpose(ctx_rgb, (2, 0, 1))
        if in_chans == 6:
            nat_bgr = self._crop_native_patch(frame_bgr, bbox, out_hw)
            nat_rgb = cv2.cvtColor(nat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            nat_chw = np.transpose(nat_rgb, (2, 0, 1))
            blob = np.concatenate([ctx_chw, nat_chw], axis=0)[None, ...]
        else:
            blob = ctx_chw[None, ...]
        return blob.astype(np.float32, copy=False)

    def check_liveness(self, frame_bgr: np.ndarray, bbox: np.ndarray) -> Tuple[bool, float]:
        """
        Returns (is_real, liveness_probability) for the detected face.
        Uses custom RepGhostFAS (.onnx or .pth) if provided, otherwise uses MiniFASNetV2.onnx.
        """
        if self.custom_onnx_loaded and self.custom_ort_session is not None:
            in_chans = getattr(self, "custom_in_chans", 3)
            blob = self._build_input_blob(frame_bgr, bbox, self.input_hw, in_chans)
            logits = self.custom_ort_session.run([self.custom_output_name], {self.custom_input_name: blob})[0]
            exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            real_prob = float(probs[0, 1])
            return real_prob >= self.config.liveness_thresh, round(real_prob, 3)

        if self.custom_ckpt_loaded and self.torch_model is not None:
            in_chans = getattr(self, "custom_in_chans", 3)
            blob = self._build_input_blob(frame_bgr, bbox, self.input_hw, in_chans)
            tensor = torch.from_numpy(blob).to(self.device)
            with torch.inference_mode():
                logits = self.torch_model(tensor)
                probs = F.softmax(logits, dim=1)
                real_prob = float(probs[0, 1].item())
            return real_prob >= self.config.liveness_thresh, round(real_prob, 3)

        # Pretrained ONNX liveness inference (class 1 = Real, class 0/2 = Fake/Print/Replay)
        patch = self._crop_with_scale(frame_bgr, bbox, self.input_hw)
        blob = np.transpose(patch.astype(np.float32), (2, 0, 1))[None, ...]
        logits = self.ort_session.run([self.output_name], {self.input_name: blob})[0]
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        real_prob = float(probs[0, 1])
        is_real = (int(np.argmax(probs[0])) == 1) and (real_prob >= self.config.liveness_thresh)
        return is_real, round(real_prob, 3)

@dataclass
class TrackStatus:
    identity: str = "Verifying..."
    similarity: float = 0.0
    is_real: Optional[bool] = None
    liveness_score: float = 0.0
    liveness_ema: Optional[float] = None
    real_streak: int = 0
    fake_streak: int = 0
    last_checked: float = 0.0
    pending: bool = False


class LaptopFacePipeline:
    def __init__(
        self,
        config: PipelineConfig,
        scrfd_onnx: Optional[str] = None,
        edgeface_onnx: Optional[str] = None,
        repghostfas_ckpt: Optional[str] = None,
    ):
        """
        Init models, variables, and start slow worker thread
        """
        self.cfg = config
        if scrfd_onnx is None:
            cand = os.path.join(config.weights_dir, "scrfd_2.5g_bnkps.onnx")
            if os.path.exists(cand):
                scrfd_onnx = cand
        if edgeface_onnx is None:
            cand = os.path.join(config.weights_dir, "edgeface_finetuned.onnx")
            if os.path.exists(cand):
                edgeface_onnx = cand
        """
        if repghostfas_ckpt is None:
            cand_onnx = os.path.join(config.weights_dir, "repghostfas_finetuned.onnx")
            cand_pth = os.path.join(config.weights_dir, "repghostfas_finetuned.pth")
            if os.path.exists(cand_onnx):
                repghostfas_ckpt = cand_onnx
            elif os.path.exists(cand_pth):
                repghostfas_ckpt = cand_pth
        """

        self.detector = SCRFDDetector(config, custom_onnx_path=scrfd_onnx)
        self.aligner = FivePointAligner(output_size=config.aligned_size)
        self.tracker = ByteTracker(config)
        self.recognizer = EdgeFaceONNX(config, custom_onnx_path=edgeface_onnx)
        self.antispoof = RepGhostFAS(config, custom_fas_ckpt=repghostfas_ckpt)

        # Gallery of enrolled users: {name: 512-D normalized embedding}
        self.user_db: Dict[str, np.ndarray] = {}
        self._load_user_db()

        self.track_status: Dict[int, TrackStatus] = {}
        self.lock = threading.Lock() # Create a MUTEX in UNLOCKED state
        self.work_queue: "queue.Queue[Optional[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]]" = (
            queue.Queue(maxsize=config.queue_maxsize)
        )

        self.running = True
        self.worker = threading.Thread(target=self._slow_worker_loop, daemon=True)
        self.worker.start()

    def _load_user_db(self):
        if os.path.exists(self.cfg.db_path):
            try:
                data = np.load(self.cfg.db_path)
                for k in data.files:
                    self.user_db[k] = data[k]
                print(f"[Database] Loaded {len(self.user_db)} enrolled user(s): {list(self.user_db.keys())}")
            except Exception as exc:
                print(f"[Database] Could not load {self.cfg.db_path}: {exc}")

    def _save_user_db(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.cfg.db_path)), exist_ok=True)
        if self.user_db:
            np.savez(self.cfg.db_path, **self.user_db)
        elif os.path.exists(self.cfg.db_path):
            os.remove(self.cfg.db_path)

    def clear_users(self):
        with self.lock:
            self.user_db.clear()
            self._save_user_db()
            for st in self.track_status.values():
                st.identity = "Unknown"
                st.similarity = 0.0
                st.last_checked = 0.0
        print("[Database] Cleared all enrolled users.")

    # Picture sign up
    def sign_up_from_frame(self, user_name: str, frame_bgr: np.ndarray) -> Tuple[bool, str]:
        """
        Enrolls a user from a camera frame:
        -) Detects the largest face & 5 landmarks with SCRFD.
        -) Verifies the face is real via RepGhostFAS.
        -) Aligns the face to 112x112 and saves the 512-D EdgeFace embedding.
        """
        dets = self.detector.detect(frame_bgr, min_score=self.cfg.track_high_thresh)
        if len(dets) > 1:
            msg = f"Multiple face detected: {len(dets)} faces."
            print(f"[Sign-Up] {msg}")
            return False, msg
        elif len(dets) == 0:
            msg = f"No face detected."
            print(f"[Sign-Up] {msg}")
            return False, msg

        face = dets[0]

        is_real, live_score = self.antispoof.check_liveness(frame_bgr, face.bbox)
        if not is_real:
            msg = f"Sign-up rejected: Spoof detected (liveness={live_score:.2f})."
            print(f"[Sign-Up] {msg}")
            return False, msg

        aligned = self.aligner.align(frame_bgr, face.landmarks)
        emb = self.recognizer.build_enrollment_template(aligned)

        with self.lock:
            existing = self.user_db.get(user_name)
            if existing is None:
                self.user_db[user_name] = emb
                tpl_count = 1
            else:
                prev_arr = np.asarray(existing, dtype=np.float32)
                if prev_arr.ndim == 1:
                    prev_arr = prev_arr[None, :]
                new_arr = np.asarray(emb, dtype=np.float32)
                if new_arr.ndim == 1:
                    new_arr = new_arr[None, :]
                stacked = np.concatenate([prev_arr, new_arr], axis=0)
                if len(stacked) > self.cfg.max_templates_per_user:
                    stacked = stacked[-self.cfg.max_templates_per_user :]
                self.user_db[user_name] = stacked
                tpl_count = int(len(stacked))
            self._save_user_db()
            # Trigger immediate re-recognition on all active tracks
            for st in self.track_status.values():
                st.last_checked = 0.0

        # Save the aligned, cropped image
        ref_img_path = os.path.join(self.cfg.weights_dir, f"enrolled_{user_name}.jpg")
        cv2.imwrite(ref_img_path, aligned)
        msg = (
            f"Signed up '{user_name}'! (template {tpl_count}/{self.cfg.max_templates_per_user}, "
            f"Liveness={live_score:.2f}, saved 112x112 crop to {ref_img_path})"
        )
        print(f"[Sign-Up] {msg}")
        return True, msg

    # Slow worker that runs RepGhostFAS and EdgeFace (T = reverify_interval_sec)
    def _slow_worker_loop(self):
        while self.running:
            try:
                job = self.work_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if job is None:
                self.work_queue.task_done()
                break

            track_id, aligned_112, full_frame, bbox = job
            try:
                # Anti-spoofing check + temporal EMA & hysteresis smoothing
                _, live_score = self.antispoof.check_liveness(full_frame, bbox)

                with self.lock:
                    prev = self.track_status.get(track_id)
                    prev_ema = prev.liveness_ema if prev is not None else None
                    prev_is_real = prev.is_real if prev is not None else None
                    real_streak = prev.real_streak if prev is not None else 0
                    fake_streak = prev.fake_streak if prev is not None else 0

                alpha = self.cfg.liveness_ema_alpha
                ema = live_score if prev_ema is None else (alpha * live_score + (1.0 - alpha) * prev_ema)

                if live_score >= self.cfg.liveness_thresh:
                    real_streak += 1
                    fake_streak = 0
                else:
                    fake_streak += 1
                    real_streak = 0

                if prev_is_real is True:
                    if ema < (self.cfg.liveness_thresh - self.cfg.liveness_hysteresis) or (
                        live_score < 0.35 and fake_streak >= 2
                    ):
                        is_real: Optional[bool] = False
                    else:
                        is_real = True
                else:
                    if ema >= self.cfg.liveness_thresh and real_streak >= self.cfg.liveness_min_real_streak:
                        is_real = True
                    elif live_score >= self.cfg.liveness_thresh and prev_is_real is None:
                        is_real = None
                    else:
                        is_real = False

                # Face embedding extraction and embedding vector comparison for face recognition
                identity = "Verifying..."
                best_sim = 0.0
                if is_real is True:
                    identity = "Unknown"
                    emb = self.recognizer.extract_embedding(aligned_112)
                    with self.lock:
                        gallery = dict(self.user_db)
                    for name, ref_emb in gallery.items():
                        sim = EdgeFaceONNX.compute_template_similarity(emb, ref_emb)
                        if sim > best_sim:
                            best_sim = sim
                            if sim >= self.cfg.similarity_thresh:
                                identity = name
                elif is_real is False:
                    identity = "SPOOF ATTACK"

                with self.lock:
                    # Update slow worker results
                    st = self.track_status.get(track_id, TrackStatus())
                    st.identity = identity
                    st.similarity = round(best_sim, 3)
                    st.is_real = is_real
                    st.liveness_ema = float(ema)
                    st.liveness_score = round(ema, 3)
                    st.real_streak = real_streak
                    st.fake_streak = fake_streak
                    st.last_checked = time.time()
                    st.pending = False
                    self.track_status[track_id] = st
            finally:
                self.work_queue.task_done()

    # Fast worker (30 fps) to run face detection, alignment, tracking
    def process_frame(self, frame_bgr: np.ndarray, banner_msg: str = "") -> np.ndarray:
        t0 = time.perf_counter()

        detections = self.detector.detect(frame_bgr, min_score=self.cfg.track_low_thresh)
        active_tracks = self.tracker.update(detections)

        vis = frame_bgr.copy()
        now = time.time()
        active_ids = set()
        latest_aligned_preview: Optional[np.ndarray] = None

        for trk in active_tracks:
            tid = trk.track_id
            active_ids.add(tid)

            aligned_112 = self.aligner.align(frame_bgr, trk.landmarks)
            if latest_aligned_preview is None:
                latest_aligned_preview = aligned_112

            with self.lock:
                if tid not in self.track_status:
                    self.track_status[tid] = TrackStatus()
                st = self.track_status[tid]

                # Dispatch to Slow Task queue only on fresh detection (not Kalman coast) using unlagged raw_bbox
                if (
                    trk.time_since_update == 0
                    and not st.pending
                    and (now - st.last_checked >= self.cfg.reverify_interval_sec)
                ):
                    if not self.work_queue.full():
                        st.pending = True
                        try:
                            self.work_queue.put_nowait((tid, aligned_112, frame_bgr.copy(), trk.raw_bbox.copy()))
                        except queue.Full:
                            st.pending = False

                identity = st.identity
                sim = st.similarity
                is_real = st.is_real
                live_score = st.liveness_score

            # Draw bounding box & 5 facial landmarks
            x1, y1, x2, y2 = trk.bbox.astype(int)
            if is_real is False:
                color = (0, 0, 255)      # Red: Spoof
            elif identity not in ("Unknown", "Verifying...", "SPOOF ATTACK"):
                color = (0, 220, 0)      # Green: Recognized User
            else:
                color = (0, 190, 255)    # Yellow/Amber: Unknown or Verifying

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            for (lx, ly) in trk.landmarks.astype(int):
                cv2.circle(vis, (lx, ly), 3, (255, 255, 0), -1)

            label = f"ID:{tid} | {identity}"
            if identity not in ("Verifying...", "SPOOF ATTACK"):
                label += f" ({sim:.2f})"
            if is_real is not None:
                label += f" | {'REAL' if is_real else 'FAKE'}:{live_score:.2f}"

            # Label background pill
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly_top = max(th + 8, y1)
            cv2.rectangle(vis, (x1, ly_top - th - 8), (x1 + tw + 8, ly_top), color, -1)
            cv2.putText(vis, label, (x1 + 4, ly_top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

        # Prune expired track states
        tracked_ids = {t.track_id for t in self.tracker.tracked}
        lost_ids = {t.track_id for t in self.tracker.lost}
        with self.lock:
            for k in [k for k in self.track_status if k not in active_ids and k not in tracked_ids and k not in lost_ids]:
                del self.track_status[k]
            enrolled_names = list(self.user_db.keys())

        # Show live 112x112 aligned face Picture-in-Picture preview in top-right corner
        if latest_aligned_preview is not None:
            h, w = vis.shape[:2]
            if h >= 140 and w >= 140:
                pip_x1, pip_y1 = w - 124, 12
                vis[pip_y1 : pip_y1 + 112, pip_x1 : pip_x1 + 112] = latest_aligned_preview
                cv2.rectangle(vis, (pip_x1, pip_y1), (pip_x1 + 112, pip_y1 + 112), (255, 255, 255), 1)
                cv2.putText(vis, "Aligned 112x112", (pip_x1 - 4, pip_y1 + 128), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        # HUD Overlay
        dt_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(1e-3, dt_ms)
        cv2.putText(
            vis,
            f"Fast Task: {dt_ms:.1f}ms ({fps:.0f} FPS) | Enrolled: {enrolled_names or ['None']}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (50, 255, 50),
            2,
        )
        cv2.putText(
            vis,
            "Controls: [R] Sign-Up / Add Pose | [N] New Name | [C] Clear DB | [Q] Quit",
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (230, 230, 230),
            1,
        )
        if banner_msg:
            cv2.putText(vis, banner_msg, (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)

        return vis

    def close(self):
        self.running = False
        try:
            self.work_queue.put_nowait(None)
        except queue.Full:
            pass
        if self.worker.is_alive():
            self.worker.join(timeout=1.0)


def main():
    parser = argparse.ArgumentParser(
        description="Real-Time Laptop Webcam Face Recognition Pipeline (SCRFD + 5-Pt Align + ByteTrack + EdgeFace + RepGhostFAS)"
    )
    parser.add_argument("--camera", type=int, default=0, help="Laptop webcam index (default: 0)")
    parser.add_argument("--user-name", type=str, default="Me", help="Default user name when pressing [R] to sign up")
    parser.add_argument("--signup-image", type=str, default=None, help="Optional: Sign up from an image file before opening camera")
    parser.add_argument("--scrfd-onnx", type=str, default=None, help="Optional path to custom SCRFD_2.5G_KPS ONNX file")
    parser.add_argument("--edgeface-onnx", type=str, default=None, help="Optional path to custom EdgeFace ONNX file")
    parser.add_argument("--repghostfas-ckpt", type=str, default=None, help="Optional path to custom RepGhostFAS (.pth or .onnx) file")
    parser.add_argument("--det-thresh", type=float, default=0.50, help="SCRFD detection threshold (default: 0.50)")
    parser.add_argument("--liveness-thresh", type=float, default=0.695, help="RepGhostFAS liveness threshold (default: 0.695)")
    parser.add_argument("--sim-thresh", type=float, default=0.48, help="EdgeFace cosine similarity threshold (default: 0.48)")
    args = parser.parse_args()

    cfg = PipelineConfig(
        camera_id=args.camera,
        track_high_thresh=args.det_thresh,
        new_track_thresh=args.det_thresh,
        liveness_thresh=args.liveness_thresh,
        similarity_thresh=args.sim_thresh,
    )
    # Config pipeline and model selection
    pipeline = LaptopFacePipeline(
        cfg,
        scrfd_onnx=args.scrfd_onnx,
        edgeface_onnx=args.edgeface_onnx,
        repghostfas_ckpt=args.repghostfas_ckpt,
    )

    # Sign up from uploaded photo before opening live camera
    if args.signup_image:
        img = cv2.imread(args.signup_image)
        if img is None:
            raise FileNotFoundError(f"Could not read --signup-image: {args.signup_image}")
        pipeline.sign_up_from_frame(args.user_name, img)

    cap = cv2.VideoCapture(cfg.camera_id)
    # Request MJPG before width/height so V4L2 webcams unlock 1280x720@30 instead of capping at YUYV 640x480
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    cap.set(cv2.CAP_PROP_FPS, cfg.target_fps)

    if not cap.isOpened():
        pipeline.close()
        raise RuntimeError(
            f"Could not open laptop camera (index {cfg.camera_id}). "
            "Check camera permissions or pass --camera 1."
        )

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = fourcc_int.to_bytes(4, "little", signed=False).decode("ascii", errors="replace")
    print(f"[Camera] Negotiated stream: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS (FOURCC={fourcc_str})")

    window_name = "Face Recognition Pipeline (SCRFD + ByteTrack + EdgeFace + RepGhostFAS)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    banner_text = ""
    banner_until = 0.0
    current_user_name = args.user_name

    print("\n" + "=" * 76)
    print("LIVE WEBCAM RUNNING!")
    print(f" - Look at the camera and press [R] (or [S]) to sign up / add a pose for '{current_user_name}'.")
    print("  - Press [N] to type a custom user name in the terminal and sign up.")
    print("  - Press [C] to clear enrolled users.")
    print("  - Press [Q] or [ESC] to quit.")
    print("=" * 76 + "\n")

    try:
        # Continously feed new frames into the processing pipeline, update labels, and intercept keyboard control
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[Camera] Failed to grab frame from webcam.")
                break

            # Flip frame horizontally (around the Y-axis) to avoid the mirror effect
            frame = cv2.flip(frame, 1)

            active_banner = banner_text if time.time() < banner_until else ""
            vis_frame = pipeline.process_frame(frame, banner_msg=active_banner)

            # Show the processed image on screen
            cv2.imshow(window_name, vis_frame)


            key = cv2.waitKey(1) & 0xFF # In several platforms, cv2.waitKey() may return a value larger than 8 bit 

            # Intercept keyboard control
            if key in (ord("q"), 27):  # 'q' or ESC
                break
            elif key in (ord("r"), ord("s")):
                ok, msg = pipeline.sign_up_from_frame(current_user_name, frame)
                banner_text = msg
                banner_until = time.time() + 4.0
            elif key == ord("n"):
                print("\n[Input] Enter new user name in terminal: ", end="", flush=True)
                typed_name = sys.stdin.readline().strip()
                if typed_name:
                    current_user_name = typed_name
                    ok, msg = pipeline.sign_up_from_frame(current_user_name, frame)
                    banner_text = msg
                    banner_until = time.time() + 4.0
            elif key == ord("c"):
                pipeline.clear_users()
                banner_text = "Cleared all enrolled users."
                banner_until = time.time() + 3.0
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pipeline.close()


if __name__ == "__main__":
    main()