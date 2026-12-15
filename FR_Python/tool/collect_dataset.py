#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hierarchical Ratio-Based Face Dataset Collector, Auto-Namer & Auto-Labeler
==========================================================================
Cross-platform (Windows DirectShow + Linux V4L2 + macOS).
Generates a structured, ratio-driven capture plan for a configurable total number
of images per person (default: 160), organized hierarchically to minimize physical
setup changes (lighting / glasses / mask / distance) while maximizing pose &
compound variation.

Hierarchy (Default Ratios — fully configurable in `RatioConfig`):
  ROOT (target_total = 160)
  ├── REAL (75% = 120)
  │   └── Lighting: norm (30%), low (30%), back (40%)
  │       └── Occlusion: clean (40%), glass (40%), mask (10%), glass+mask (10%)
  │           └── Distance: close [0.5-0.75m] (70%), far [1.5-2.0m] (30%)
  │               └── Pose & Variations: front, yawl, yawr, pitchu, pitchd,
  │                   rolll, rollr, + compound poses (yawl+pitchd, yawr+pitchu, ...)
  └── SPOOF (25% = 40, clean face photo on phone/paper, varied tilt & lighting)
      ├── Phone Replay (`spoof-oled`, 60% = 24)
      └── Paper Print  (`spoof-printm`, 40% = 16)

Outputs:
  1. Uncompressed PNG images named in the exact 9-field schema:
       {0:id}_{1:role}_{2:live}_{3:pose}_{4:light}_{5:dist}_{6:occ}_{7:deg}_{8:seq}.png
  2. Matching LabelMe `.json` files (BBox + 5 landmarks) via live SCRFD (if installed).
  3. Lossless `.zip` bundle ready for contributors to share.

Controls:
  [SPACE] : Capture immediately (or start countdown if Timer Mode is ON)
  [T]     : Start timed countdown capture (default 5s, configurable in [M] menu)
  [M]     : Toggle hidden Camera & Timer Settings menu (custom dark UI)
  [R]     : Reset camera settings to system/driver defaults
  [D]     : (Windows DirectShow) Open native Windows hardware Driver Dialog
            (contains manufacturer's own "Default" button)
  [B]     : Undo last capture (deletes PNG + JSON from disk) or cancel countdown
  [S]     : Skip 1 shot
  [N]     : Skip entire current setup block
  [Q/ESC] : Finish and package zip bundle

Usage:
    python collect_dataset.py --person-id p02 --role knw --target-total 160
"""

import os
import re
import sys
import json
import time
import shutil
import zipfile
import argparse
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False


LANDMARK_NAMES = ["leye", "reye", "nose", "lmouth", "rmouth"]
IS_WINDOWS = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")


# ==============================================================================
# 1. CONFIGURABLE HIERARCHICAL RATIOS
# ==============================================================================

@dataclass
class RatioConfig:
    """
    Centralized ratio table. All ratios inside a dictionary are automatically
    normalized to sum to 1.0, and integer counts are allocated using the
    Largest Remainder Method so total shots ALWAYS equal `target_total`.
    """
    target_total: int = 160

    # Level 1: Real vs Spoof (normalized to 75% / 25% -> 120 real + 40 spoof at N=160)
    top_level: Dict[str, float] = field(default_factory=lambda: {
        "real": 0.75,
        "spoof": 0.25,
    })

    # Level 2 (under REAL): Lighting conditions
    real_lighting: Dict[str, float] = field(default_factory=lambda: {
        "norm": 0.30,
        "low": 0.30,
        "back": 0.40,
    })

    # Level 3 (under REAL -> Lighting): Occlusion combinations
    # 40% no-glass/no-mask, 40% glass/no-mask, 10% mask only, 10% glass+mask
    real_occlusion: Dict[str, float] = field(default_factory=lambda: {
        "clean": 0.40,
        "glass": 0.40,
        "mask": 0.10,
        "glass+mask": 0.10,
    })

    # Level 4 (under REAL -> Lighting -> Occlusion): Distance
    # close (~0.5 - 0.75m): 70%, far (~1.5 - 2.0m): 30%
    real_distance: Dict[str, float] = field(default_factory=lambda: {
        "close": 0.70,
        "far": 0.30,
    })

    # Level 2 (under SPOOF): Attack medium (Phone 60%, Paper 40%)
    spoof_medium: Dict[str, float] = field(default_factory=lambda: {
        "spoof-oled": 0.60,
        "spoof-printm": 0.40,
    })

    # Level 3 (under SPOOF -> Medium): Lighting variations during spoof attack
    spoof_lighting: Dict[str, float] = field(default_factory=lambda: {
        "norm": 0.50,
        "low": 0.25,
        "back": 0.25,
    })


def allocate_counts(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    """
    Allocates `total` integer shots across keys in `ratios` using the Largest Remainder
    Method (Hamilton apportionment) so counts are strictly proportional and sum == total.
    """
    if total <= 0 or not ratios:
        return {k: 0 for k in ratios}
    weight_sum = sum(ratios.values())
    raw = {k: total * (v / weight_sum) for k, v in ratios.items()}
    floors = {k: int(np.floor(val)) for k, val in raw.items()}
    remainder = total - sum(floors.values())
    sorted_keys = sorted(raw.keys(), key=lambda k: (raw[k] - floors[k]), reverse=True)
    for k in sorted_keys[:remainder]:
        floors[k] += 1
    return floors


# ==============================================================================
# 2. POSE & VARIATION POOLS (SINGLE-VARIABLE + COMPOUND VARIATIONS)
# ==============================================================================

REAL_POSE_VARIATIONS: List[Tuple[str, str]] = [
    ("front", "Look STRAIGHT at camera, neutral expression"),
    ("yawl", "Turn head LEFT (~25-30 deg), eyes toward camera"),
    ("yawr", "Turn head RIGHT (~25-30 deg), eyes toward camera"),
    ("pitchu", "Tilt chin UP (~20 deg)"),
    ("pitchd", "Tilt chin DOWN (~20 deg)"),
    ("rolll", "Tilt head toward LEFT shoulder (~15-20 deg)"),
    ("rollr", "Tilt head toward RIGHT shoulder (~15-20 deg)"),
    ("yawl+pitchd", "COMPOUND: Turn LEFT (~25 deg) + chin DOWN"),
    ("yawr+pitchu", "COMPOUND: Turn RIGHT (~25 deg) + chin UP"),
    ("yawl+pitchu", "COMPOUND: Turn LEFT (~25 deg) + chin UP"),
    ("yawr+pitchd", "COMPOUND: Turn RIGHT (~25 deg) + chin DOWN"),
    ("front", "Look STRAIGHT with slight smile / shift head slightly"),
    ("yawl", "Stronger turn LEFT (~40 deg)"),
    ("yawr", "Stronger turn RIGHT (~40 deg)"),
    ("yawl+rolll", "COMPOUND: Turn LEFT + tilt head LEFT"),
    ("yawr+rollr", "COMPOUND: Turn RIGHT + tilt head RIGHT"),
]

SPOOF_VARIATIONS: List[Tuple[str, str, str]] = [
    ("front", "close", "Hold spoof FLAT & STRAIGHT (~0.4-0.6m), full face centered"),
    ("yawl", "close", "Tilt spoof object LEFT (~15-25 deg) to vary screen/paper glare"),
    ("yawr", "close", "Tilt spoof object RIGHT (~15-25 deg) to vary reflection"),
    ("pitchu", "close", "Tilt top of spoof BACKWARD (~20 deg)"),
    ("pitchd", "close", "Tilt top of spoof FORWARD (~20 deg)"),
    ("rolll", "close", "Rotate spoof COUNTER-CLOCKWISE (~15 deg)"),
    ("rollr", "close", "Rotate spoof CLOCKWISE (~15 deg)"),
    ("front", "mid", "Hold spoof FURTHER (~0.9-1.2m) so bezels / paper edges are visible"),
    ("yawl+pitchu", "close", "COMPOUND: Tilt spoof LEFT + UP to catch room light reflection"),
    ("yawr+pitchd", "mid", "COMPOUND: Hold mid-distance + tilt RIGHT & DOWN"),
    ("front", "close", "Move spoof slightly off-center (left/right) or bend paper slightly"),
    ("yawl", "mid", "Mid-distance (~1.0m) + tilt spoof LEFT (~20 deg)"),
]

LIGHT_GUIDANCE = {
    "norm": "NORMAL room lighting (even light on face)",
    "low": "LOW LIGHT (dim room lights / move to darker spot)",
    "back": "BACKLIGHT (bright window or lamp directly BEHIND head)",
}

OCC_GUIDANCE = {
    "clean": "NO glasses, NO mask",
    "glass": "WEAR GLASSES, no mask",
    "mask": "WEAR MASK, no glasses",
    "glass+mask": "WEAR GLASSES + MASK",
}

DIST_GUIDANCE = {
    "close": "CLOSE (~0.5 - 0.75m)",
    "far": "FAR (~1.5 - 2.0m)",
    "mid": "MID (~0.9 - 1.2m)",
}


# ==============================================================================
# 3. HIERARCHICAL CAPTURE PLAN BUILDER
# ==============================================================================

@dataclass
class ShotSpec:
    block_id: str
    hierarchy_path: str
    instruction: str
    role_override: Optional[str]
    live: str
    pose: str
    light: str
    dist: str
    occ: str
    deg: str = "raw"


def build_hierarchical_plan(
    cfg: RatioConfig,
    mode: str = "both",
    include_gallery: bool = True,
) -> List[ShotSpec]:
    plan: List[ShotSpec] = []

    if mode == "both":
        top_counts = allocate_counts(cfg.target_total, cfg.top_level)
        n_real = top_counts["real"]
        n_spoof = top_counts["spoof"]
    elif mode == "real":
        n_real, n_spoof = cfg.target_total, 0
    else:
        n_real, n_spoof = 0, cfg.target_total

    if n_real > 0:
        gallery_reserved = 1 if include_gallery else 0
        if gallery_reserved:
            plan.append(ShotSpec(
                block_id="GALLERY_SIGNUP",
                hierarchy_path="SIGN-UP GALLERY (1-Shot Reference)",
                instruction="Look STRAIGHT, neutral face, NORMAL light, NO glasses/mask (~0.75-1.0m).",
                role_override="gal",
                live="real",
                pose="front",
                light="norm",
                dist="mid",
                occ="clean",
            ))

        remaining_real = max(0, n_real - gallery_reserved)
        light_counts = allocate_counts(remaining_real, cfg.real_lighting)
        pose_cursor = 0

        for light_key, light_n in light_counts.items():
            if light_n <= 0:
                continue
            occ_counts = allocate_counts(light_n, cfg.real_occlusion)

            for occ_key, occ_n in occ_counts.items():
                if occ_n <= 0:
                    continue
                dist_counts = allocate_counts(occ_n, cfg.real_distance)
                block_id = f"REAL_{light_key}_{occ_key}"

                for dist_key, dist_n in dist_counts.items():
                    if dist_n <= 0:
                        continue
                    for i in range(dist_n):
                        idx = (i if dist_n >= 7 else pose_cursor + i) % len(REAL_POSE_VARIATIONS)
                        pose_tag, pose_prompt = REAL_POSE_VARIATIONS[idx]
                        plan.append(ShotSpec(
                            block_id=block_id,
                            hierarchy_path=f"REAL > Light:{light_key.upper()} > Occ:{occ_key.upper()} > Dist:{dist_key.upper()}",
                            instruction=f"[{DIST_GUIDANCE[dist_key]} | {OCC_GUIDANCE[occ_key]}] {pose_prompt}",
                            role_override=None,
                            live="real",
                            pose=pose_tag,
                            light=light_key,
                            dist=dist_key,
                            occ=occ_key,
                        ))
                    pose_cursor = (pose_cursor + dist_n) % len(REAL_POSE_VARIATIONS)

    if n_spoof > 0:
        med_counts = allocate_counts(n_spoof, cfg.spoof_medium)
        spoof_cursor = 0

        for med_key, med_n in med_counts.items():
            if med_n <= 0:
                continue
            med_label = "PHONE SCREEN (OLED)" if med_key == "spoof-oled" else "PRINTED PAPER"
            s_light_counts = allocate_counts(med_n, cfg.spoof_lighting)

            for light_key, light_n in s_light_counts.items():
                if light_n <= 0:
                    continue
                block_id = f"SPOOF_{med_key}_{light_key}"
                for i in range(light_n):
                    pose_tag, dist_tag, spoof_prompt = SPOOF_VARIATIONS[(spoof_cursor + i) % len(SPOOF_VARIATIONS)]
                    plan.append(ShotSpec(
                        block_id=block_id,
                        hierarchy_path=f"SPOOF > {med_label} > Light:{light_key.upper()}",
                        instruction=f"[{LIGHT_GUIDANCE[light_key]}] {spoof_prompt}",
                        role_override=None,
                        live=med_key,
                        pose=pose_tag,
                        light=light_key,
                        dist=dist_tag,
                        occ="clean",
                    ))
                spoof_cursor = (spoof_cursor + light_n) % len(SPOOF_VARIATIONS)

    return plan


def print_plan_summary(plan: List[ShotSpec], cfg: RatioConfig):
    print("\n" + "=" * 78)
    print(f"HIERARCHICAL COLLECTION PLAN SUMMARY (Total Shots = {len(plan)} / Target = {cfg.target_total})")
    print("=" * 78)

    real_shots = [s for s in plan if s.live == "real"]
    spoof_shots = [s for s in plan if s.live != "real"]
    print(f"1. REAL  : {len(real_shots):3d} shots ({len(real_shots) / max(1, len(plan)) * 100:5.1f}%)")

    for lk in cfg.real_lighting:
        l_list = [s for s in real_shots if s.light == lk and s.role_override != "gal"]
        print(f"   ├── Light [{lk:<4s}] : {len(l_list):2d} shots")
        for ok in cfg.real_occlusion:
            o_list = [s for s in l_list if s.occ == ok]
            c_n = sum(1 for s in o_list if s.dist == "close")
            f_n = sum(1 for s in o_list if s.dist == "far")
            print(f"   │   ├── Occ [{ok:<10s}] : {len(o_list):2d} shots (close={c_n:2d}, far={f_n:2d})")

    gal_n = sum(1 for s in real_shots if s.role_override == "gal")
    if gal_n:
        print(f"   └── Gallery [gal]   : {gal_n:2d} shot (1-shot sign-up reference)")

    print(f"\n2. SPOOF : {len(spoof_shots):3d} shots ({len(spoof_shots) / max(1, len(plan)) * 100:5.1f}%)")
    for mk in cfg.spoof_medium:
        m_list = [s for s in spoof_shots if s.live == mk]
        by_light = {lk: sum(1 for s in m_list if s.light == lk) for lk in cfg.spoof_lighting}
        print(f"   ├── Medium [{mk:<12s}] : {len(m_list):2d} shots  {by_light}")
    print("=" * 78 + "\n")


# ==============================================================================
# 4. CROSS-PLATFORM CAMERA BACKEND (WINDOWS DIRECTSHOW + LINUX V4L2) & MENU
# ==============================================================================

def open_camera_cross_platform(camera_id: int) -> Tuple[cv2.VideoCapture, str]:
    """
    Opens the webcam using the optimal native backend per OS:
      - Windows: DirectShow (`cv2.CAP_DSHOW`) for fast startup, reliable property
        control, and native Driver Settings dialog (`CAP_PROP_SETTINGS`).
      - Linux: V4L2 (`cv2.CAP_V4L2`).
      - macOS / fallback: Default OpenCV backend.
    """
    if IS_WINDOWS:
        cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap, "Windows DirectShow"
        cap.release()
    elif IS_LINUX:
        cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        if cap.isOpened():
            return cap, "Linux V4L2"
        cap.release()

    cap = cv2.VideoCapture(camera_id)
    return cap, "Default OpenCV"


def query_v4l2_system_controls(camera_id: int) -> Dict[str, Dict[str, int]]:
    """
    On Linux, queries V4L2 kernel driver (`v4l2-ctl --list-ctrls`) for true
    hardware min, max, factory `default`, and current `value`.
    """
    controls: Dict[str, Dict[str, int]] = {}
    if not IS_LINUX or shutil.which("v4l2-ctl") is None:
        return controls

    dev_path = f"/dev/video{camera_id}"
    try:
        res = subprocess.run(
            ["v4l2-ctl", "-d", dev_path, "--list-ctrls"],
            capture_output=True, text=True, timeout=2.0
        )
        if res.returncode != 0:
            return controls
        line_re = re.compile(r"^\s*([a-z0-9_]+)\s+0x[0-9a-f]+\s+\(([^)]+)\)\s*:\s*(.+)$")
        for line in res.stdout.splitlines():
            m = line_re.match(line)
            if not m:
                continue
            name, attrs_str = m.group(1), m.group(3)
            attrs: Dict[str, int] = {}
            for kv in re.findall(r"(min|max|step|default|value)=(-?\d+)", attrs_str):
                attrs[kv[0]] = int(kv[1])
            if "default" in attrs and "value" in attrs:
                controls[name] = attrs
    except Exception:
        pass
    return controls


class CameraAndTimerMenu:
    """
    Cross-platform custom dark-theme OpenCV settings panel toggled via [M].
    - Linux: Reads and resets TRUE kernel driver factory defaults via `v4l2-ctl`.
    - Windows (DirectShow):
        1. Resets all camera controls to UVC defaults + re-enables Auto-Exposure
           & Auto-White-Balance via DirectShow, then syncs slider positions.
        2. Provides a dedicated [WIN DRIVER DIALOG (D)] button (`CAP_PROP_SETTINGS`)
           that opens the webcam manufacturer's native Windows driver sheet
           (which has the hardware's exact factory "Default" button).
    """

    WINDOW_NAME = "Camera & Timer Settings [Press M to Hide]"
    PANEL_W = 580
    PANEL_H = 510 if IS_WINDOWS else 470
    SLIDER_X1 = 235
    SLIDER_X2 = 485

    def __init__(self, cap: cv2.VideoCapture, camera_id: int = 0, backend_name: str = "", default_timer_sec: int = 5):
        self.cap = cap
        self.camera_id = camera_id
        self.backend_name = backend_name
        self.dev_path = f"/dev/video{camera_id}"
        self.is_open = False
        self.dragging_key: Optional[str] = None
        self.reset_flash_until = 0.0

        self.timer_seconds = int(np.clip(default_timer_sec, 0, 15))
        self.space_uses_timer = False

        self.v4l2_ctrls = query_v4l2_system_controls(camera_id)
        self.use_v4l2 = len(self.v4l2_ctrls) > 0

        if self.use_v4l2:
            print(f"[Camera] Backend: {backend_name} | Loaded true V4L2 driver defaults ({len(self.v4l2_ctrls)} controls).")
        elif IS_WINDOWS:
            print(f"[Camera] Backend: {backend_name} | Press [D] in menu to open native Windows Hardware Driver Dialog.")
        else:
            print(f"[Camera] Backend: {backend_name} | Using standard UVC defaults.")

        self.sliders: List[Dict[str, Any]] = [
            {"key": "timer_seconds", "label": "Timer Delay (sec)", "min": 0, "max": 15, "val": self.timer_seconds, "default": self.timer_seconds, "toggle": False, "v4l2_name": None, "cv_prop": None},
            {"key": "space_uses_timer", "label": "SPACE Uses Timer", "min": 0, "max": 1, "val": 0, "default": 0, "toggle": True, "v4l2_name": None, "cv_prop": None},
            self._make_cam_slider("brightness", "Brightness", ["brightness"], cv2.CAP_PROP_BRIGHTNESS, 0, 255, 128),
            self._make_cam_slider("contrast", "Contrast", ["contrast"], cv2.CAP_PROP_CONTRAST, 0, 255, 128),
            self._make_cam_slider("saturation", "Saturation", ["saturation"], cv2.CAP_PROP_SATURATION, 0, 255, 128),
            self._make_cam_slider("gain", "Gain", ["gain"], cv2.CAP_PROP_GAIN, 0, 255, 0),
            self._make_cam_slider("sharpness", "Sharpness", ["sharpness"], cv2.CAP_PROP_SHARPNESS, 0, 255, 128),
            self._make_auto_exposure_slider(),
            self._make_cam_slider("exposure", "Exposure", ["exposure_time_absolute", "exposure_absolute"], cv2.CAP_PROP_EXPOSURE, -13, -1 if IS_WINDOWS else 7, -5),
        ]

        self.reset_btn_rect = (25, 412, 345, 452)
        self.close_btn_rect = (365, 412, 555, 452)
        self.win_driver_btn_rect = (25, 462, 555, 498) if IS_WINDOWS else None

    def _make_cam_slider(
        self, key: str, label: str, v4l2_candidates: List[str], cv_prop: int,
        fb_min: int, fb_max: int, fb_default: int
    ) -> Dict[str, Any]:
        for name in v4l2_candidates:
            if name in self.v4l2_ctrls:
                c = self.v4l2_ctrls[name]
                return {
                    "key": key,
                    "label": f"{label} ({c['min']}..{c['max']})",
                    "min": c["min"],
                    "max": c["max"],
                    "val": c["value"],
                    "default": c["default"],
                    "toggle": False,
                    "v4l2_name": name,
                    "cv_prop": cv_prop,
                }
        cur = self.cap.get(cv_prop)
        if cur is None or np.isnan(cur) or cur < fb_min or cur > fb_max:
            cur_val = fb_default
        elif 0.0 < cur <= 1.0 and fb_max == 255:
            cur_val = int(round(cur * 255))
        else:
            cur_val = int(round(cur))
        return {
            "key": key,
            "label": f"{label} ({fb_min}..{fb_max})",
            "min": fb_min,
            "max": fb_max,
            "val": cur_val,
            "default": fb_default,
            "toggle": False,
            "v4l2_name": None,
            "cv_prop": cv_prop,
        }

    def _make_auto_exposure_slider(self) -> Dict[str, Any]:
        for name in ("auto_exposure", "exposure_auto"):
            if name in self.v4l2_ctrls:
                c = self.v4l2_ctrls[name]
                return {
                    "key": "auto_exposure",
                    "label": "Auto Exposure",
                    "min": 0,
                    "max": 1,
                    "val": 1 if c["value"] != 1 else 0,
                    "default": 1 if c["default"] != 1 else 0,
                    "v4l2_default_raw": c["default"],
                    "toggle": True,
                    "v4l2_name": name,
                    "cv_prop": cv2.CAP_PROP_AUTO_EXPOSURE,
                }
        return {
            "key": "auto_exposure",
            "label": "Auto Exposure",
            "min": 0,
            "max": 1,
            "val": 1,
            "default": 1,
            "v4l2_default_raw": 3,
            "toggle": True,
            "v4l2_name": None,
            "cv_prop": cv2.CAP_PROP_AUTO_EXPOSURE,
        }

    def _set_v4l2_ctrl(self, ctrl_name: str, val: int) -> bool:
        try:
            res = subprocess.run(
                ["v4l2-ctl", "-d", self.dev_path, f"--set-ctrl={ctrl_name}={val}"],
                capture_output=True, text=True, timeout=1.0
            )
            return res.returncode == 0
        except Exception:
            return False

    def _apply_slider_value(self, slider: Dict[str, Any], val: int):
        key = slider["key"]
        if key == "timer_seconds":
            self.timer_seconds = int(val)
            return
        if key == "space_uses_timer":
            self.space_uses_timer = bool(val)
            return

        v4l2_name = slider.get("v4l2_name")
        cv_prop = slider.get("cv_prop")

        if key == "auto_exposure":
            if v4l2_name and self._set_v4l2_ctrl(v4l2_name, slider.get("v4l2_default_raw", 3) if val == 1 else 1):
                return
            if IS_WINDOWS:
                # DirectShow: 0.75 = Auto Exposure ON, 0.25 = Manual Exposure
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if val == 1 else 0.25)
            else:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3.0 if val == 1 else 1.0)
            return

        if v4l2_name and self._set_v4l2_ctrl(v4l2_name, int(val)):
            return
        if cv_prop is not None:
            self.cap.set(cv_prop, float(val))

    def sync_sliders_from_camera(self):
        """Re-reads current hardware values into the sliders (useful after Windows Driver Dialog)."""
        if self.use_v4l2:
            fresh = query_v4l2_system_controls(self.camera_id)
            for s in self.sliders:
                vname = s.get("v4l2_name")
                if vname and vname in fresh:
                    if s["key"] == "auto_exposure":
                        s["val"] = 1 if fresh[vname]["value"] != 1 else 0
                    else:
                        s["val"] = fresh[vname]["value"]
            return

        for s in self.sliders:
            prop = s.get("cv_prop")
            if prop is None or s["key"] == "auto_exposure":
                continue
            cur = self.cap.get(prop)
            if cur is not None and not np.isnan(cur) and s["min"] <= cur <= s["max"]:
                s["val"] = int(round(cur))

    def open_windows_driver_dialog(self):
        """
        On Windows (DirectShow), opens the webcam manufacturer's native Property Sheet
        containing hardware-exact ranges and the driver's built-in 'Default' button.
        """
        if not IS_WINDOWS:
            print("[Settings] Native Driver Dialog is only available on Windows DirectShow.")
            return
        print("[Settings] Opening Windows DirectShow Camera Driver Dialog...")
        self.cap.set(cv2.CAP_PROP_SETTINGS, 1)
        self.sync_sliders_from_camera()

    def reset_camera_defaults(self):
        """
        Resets camera controls to system/hardware factory defaults:
          - Linux V4L2: Resets EVERY kernel control to its hardware `default=`.
          - Windows / macOS: Re-enables Auto-Exposure & Auto-White-Balance and
            resets all DirectShow/UVC properties to neutral factory defaults.
        """
        if self.use_v4l2:
            for ctrl_name, info in self.v4l2_ctrls.items():
                if "auto" in ctrl_name:
                    self._set_v4l2_ctrl(ctrl_name, info["default"])
            for ctrl_name, info in self.v4l2_ctrls.items():
                if "auto" not in ctrl_name:
                    self._set_v4l2_ctrl(ctrl_name, info["default"])
            for s in self.sliders:
                if s["key"] not in ("timer_seconds", "space_uses_timer"):
                    s["val"] = s["default"]
        else:
            # Re-enable hardware auto white balance & auto exposure first
            self.cap.set(cv2.CAP_PROP_AUTO_WB, 1.0)
            if IS_WINDOWS:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            else:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3.0)

            for s in self.sliders:
                if s["key"] not in ("timer_seconds", "space_uses_timer"):
                    s["val"] = s["default"]
                    self._apply_slider_value(s, s["default"])
            self.sync_sliders_from_camera()

        self.reset_flash_until = time.time() + 1.2
        print(f"[Settings] Reset camera defaults ({self.backend_name}).")

    def _row_y(self, idx: int) -> int:
        return 62 + idx * 37

    def _update_from_mouse_x(self, slider: Dict[str, Any], x: int):
        if slider["toggle"]:
            return
        ratio = np.clip((x - self.SLIDER_X1) / float(self.SLIDER_X2 - self.SLIDER_X1), 0.0, 1.0)
        new_val = int(round(slider["min"] + ratio * (slider["max"] - slider["min"])))
        if new_val != slider["val"]:
            slider["val"] = new_val
            self._apply_slider_value(slider, new_val)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: Any):
        if event == cv2.EVENT_LBUTTONDOWN:
            rx1, ry1, rx2, ry2 = self.reset_btn_rect
            if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                self.reset_camera_defaults()
                return
            cx1, cy1, cx2, cy2 = self.close_btn_rect
            if cx1 <= x <= cx2 and cy1 <= y <= cy2:
                self.close()
                return
            if self.win_driver_btn_rect is not None:
                wx1, wy1, wx2, wy2 = self.win_driver_btn_rect
                if wx1 <= x <= wx2 and wy1 <= y <= wy2:
                    self.open_windows_driver_dialog()
                    return
            for idx, s in enumerate(self.sliders):
                ry = self._row_y(idx)
                if abs(y - ry) <= 15 and (self.SLIDER_X1 - 12) <= x <= (self.SLIDER_X2 + 65):
                    if s["toggle"]:
                        s["val"] = 1 - s["val"]
                        self._apply_slider_value(s, s["val"])
                    else:
                        self.dragging_key = s["key"]
                        self._update_from_mouse_x(s, x)
                    return

        elif event == cv2.EVENT_MOUSEMOVE and self.dragging_key is not None:
            for s in self.sliders:
                if s["key"] == self.dragging_key:
                    self._update_from_mouse_x(s, x)
                    break

        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging_key = None

    def open(self):
        if self.is_open:
            return
        flags = cv2.WINDOW_NORMAL
        if hasattr(cv2, "WINDOW_GUI_NORMAL"):
            flags |= cv2.WINDOW_GUI_NORMAL
        cv2.namedWindow(self.WINDOW_NAME, flags)
        cv2.resizeWindow(self.WINDOW_NAME, self.PANEL_W, self.PANEL_H)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        self.is_open = True
        self.render()

    def close(self):
        if not self.is_open:
            return
        self.dragging_key = None
        try:
            cv2.destroyWindow(self.WINDOW_NAME)
        except cv2.error:
            pass
        self.is_open = False

    def toggle(self):
        if self.is_open:
            self.close()
        else:
            self.open()

    def render(self):
        if not self.is_open:
            return
        try:
            if cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                self.is_open = False
                return
        except cv2.error:
            self.is_open = False
            return

        canvas = np.full((self.PANEL_H, self.PANEL_W, 3), (30, 32, 36), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX

        cv2.rectangle(canvas, (0, 0), (self.PANEL_W, 38), (48, 52, 60), -1)
        cv2.putText(
            canvas,
            f"CAMERA & TIMER SETTINGS ({self.backend_name})",
            (16, 25), font, 0.50, (100, 235, 255), 1, cv2.LINE_AA
        )

        for idx, s in enumerate(self.sliders):
            y = self._row_y(idx)
            if idx == 2:
                cv2.line(canvas, (16, y - 20), (self.PANEL_W - 16, y - 20), (70, 74, 82), 1)

            cv2.putText(canvas, s["label"], (16, y + 5), font, 0.46, (240, 240, 240), 1, cv2.LINE_AA)

            if s["toggle"]:
                is_on = bool(s["val"])
                pill_color = (50, 185, 80) if is_on else (85, 85, 92)
                cv2.rectangle(canvas, (self.SLIDER_X1, y - 11), (self.SLIDER_X1 + 88, y + 11), pill_color, -1)
                cv2.rectangle(canvas, (self.SLIDER_X1, y - 11), (self.SLIDER_X1 + 88, y + 11), (180, 180, 180), 1)
                txt = "ON" if is_on else "OFF"
                cv2.putText(canvas, txt, (self.SLIDER_X1 + 28, y + 5), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                ratio = (s["val"] - s["min"]) / float(max(1, s["max"] - s["min"]))
                knob_x = int(self.SLIDER_X1 + ratio * (self.SLIDER_X2 - self.SLIDER_X1))
                cv2.line(canvas, (self.SLIDER_X1, y), (self.SLIDER_X2, y), (95, 100, 110), 4)
                cv2.line(canvas, (self.SLIDER_X1, y), (knob_x, y), (235, 165, 45), 4)
                cv2.circle(canvas, (knob_x, y), 8, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (knob_x, y), 8, (40, 120, 220), 2, cv2.LINE_AA)

                val_str = f"{s['val']}s" if s["key"] == "timer_seconds" else str(s["val"])
                cv2.putText(canvas, val_str, (self.SLIDER_X2 + 14, y + 5), font, 0.50, (120, 240, 160), 1, cv2.LINE_AA)

        rx1, ry1, rx2, ry2 = self.reset_btn_rect
        reset_active = time.time() < self.reset_flash_until
        btn_col = (50, 175, 90) if reset_active else (55, 85, 175)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), btn_col, -1)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (200, 210, 230), 1)
        btn_label = "DEFAULTS RESTORED!" if reset_active else "RESET SYSTEM DEFAULTS [R]"
        cv2.putText(canvas, btn_label, (rx1 + 26, ry1 + 26), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        cx1, cy1, cx2, cy2 = self.close_btn_rect
        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (75, 78, 86), -1)
        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (180, 180, 180), 1)
        cv2.putText(canvas, "HIDE MENU [M]", (cx1 + 28, cy1 + 26), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        if self.win_driver_btn_rect is not None:
            wx1, wy1, wx2, wy2 = self.win_driver_btn_rect
            cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), (60, 110, 115), -1)
            cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), (180, 220, 225), 1)
            cv2.putText(
                canvas,
                "OPEN WINDOWS CAMERA DRIVER DIALOG (Exact Hardware Defaults) [D]",
                (wx1 + 24, wy1 + 24), font, 0.44, (255, 255, 255), 1, cv2.LINE_AA
            )

        cv2.imshow(self.WINDOW_NAME, canvas)


# ==============================================================================
# 5. OPTIONAL LIVE SCRFD AUTO-LABELER (LABELME JSON GENERATOR)
# ==============================================================================

class LiveSCRFDLabeler:
    def __init__(self, det_pack: str = "buffalo_l", det_thresh: float = 0.30):
        self.enabled = False
        self.detector = None
        if not INSIGHTFACE_AVAILABLE:
            print("[Auto-Label] `insightface` not installed -> saving PNGs only (run build_ground_truth.py prelabel later).")
            return
        try:
            available = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
            ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
            app = FaceAnalysis(name=det_pack, allowed_modules=["detection"], providers=providers)
            app.prepare(ctx_id=ctx_id, det_thresh=det_thresh, det_size=(640, 640))
            self.detector = app.det_model
            self.enabled = True
            print(f"[Auto-Label] Live SCRFD auto-labeler ready ({det_pack} on {providers[0]}).")
        except Exception as exc:
            print(f"[Auto-Label] SCRFD init warning ({exc}) -> saving PNGs only.")

    def detect_primary_face(self, frame_bgr: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        if not self.enabled or self.detector is None:
            return None
        bboxes, kpss = self.detector.detect(frame_bgr, input_size=(640, 640), max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0 or kpss is None:
            return None
        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        best_i = int(np.argmax(bboxes[:, 4] * np.sqrt(np.maximum(1.0, areas))))
        return bboxes[best_i, :4].astype(np.float32), kpss[best_i].astype(np.float32).reshape(5, 2), float(bboxes[best_i, 4])

    @staticmethod
    def save_labelme_json(
        img_path: str, img_h: int, img_w: int, person_id: str,
        bbox: Optional[np.ndarray], landmarks: Optional[np.ndarray],
    ) -> str:
        shapes = []
        if bbox is not None and landmarks is not None:
            x1, y1, x2, y2 = bbox.tolist()
            shapes.append({
                "label": f"face_0:{person_id}",
                "points": [[round(float(x1), 2), round(float(y1), 2)], [round(float(x2), 2), round(float(y2), 2)]],
                "group_id": 0,
                "shape_type": "rectangle",
                "flags": {},
            })
            for pt_idx, pt_name in enumerate(LANDMARK_NAMES):
                lx, ly = landmarks[pt_idx].tolist()
                shapes.append({
                    "label": f"{pt_name}_0",
                    "points": [[round(float(lx), 2), round(float(ly), 2)]],
                    "group_id": 0,
                    "shape_type": "point",
                    "flags": {},
                })

        labelme_data = {
            "version": "5.4.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": os.path.basename(img_path),
            "imageData": None,
            "imageHeight": int(img_h),
            "imageWidth": int(img_w),
        }
        json_path = os.path.splitext(img_path)[0] + ".json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(labelme_data, f, indent=2)
        return json_path


# ==============================================================================
# 6. UI TEXT WRAPPING, SHARPNESS & MAIN INTERACTIVE LOOP
# ==============================================================================

def wrap_text_lines(text: str, max_width_px: int, font: int, font_scale: float, thickness: int) -> List[str]:
    words = text.split(" ")
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        (tw, _), _ = cv2.getTextSize(candidate, font, font_scale, thickness)
        if tw <= max_width_px or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def compute_sharpness(frame_bgr: np.ndarray, bbox: Optional[np.ndarray] = None) -> float:
    if bbox is not None:
        h, w = frame_bgr.shape[:2]
        x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
        x2, y2 = min(w, int(bbox[2])), min(h, int(bbox[3]))
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size > 0:
            return float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    return float(cv2.Laplacian(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def next_available_seq(out_dir: str, prefix_8fields: str) -> int:
    seq = 1
    while os.path.exists(os.path.join(out_dir, f"{prefix_8fields}_{seq:02d}.png")):
        seq += 1
    return seq


def package_zip(files: List[str], zip_path: str):
    if not files:
        return
    os.makedirs(os.path.dirname(os.path.abspath(zip_path)), exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in files:
            if os.path.exists(fpath):
                zf.write(fpath, arcname=os.path.basename(fpath))
    print(f"[Package] Created lossless zip bundle ({len(files)} files): {zip_path}")


def run_collector(
    person_id: str,
    default_role: str,
    mode: str,
    cfg: RatioConfig,
    out_root: str,
    camera_id: int,
    auto_label: bool,
    det_pack: str,
    win_width: int = 1440,
    win_height: int = 810,
    default_timer_sec: int = 5,
):
    plan = build_hierarchical_plan(cfg, mode=mode, include_gallery=(default_role == "knw"))
    print_plan_summary(plan, cfg)

    session_dir = os.path.join(out_root, f"{person_id}_{mode}")
    os.makedirs(session_dir, exist_ok=True)

    labeler = LiveSCRFDLabeler(det_pack=det_pack) if auto_label else None

    cap, backend_name = open_camera_cross_platform(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam (camera index {camera_id}).")

    win_name = f"Hierarchical Face Collector - {person_id} ({default_role})"
    win_flags = cv2.WINDOW_NORMAL
    if hasattr(cv2, "WINDOW_GUI_NORMAL"):
        win_flags |= cv2.WINDOW_GUI_NORMAL
    cv2.namedWindow(win_name, win_flags)
    cv2.resizeWindow(win_name, win_width, win_height)

    settings_menu = CameraAndTimerMenu(
        cap, camera_id=camera_id, backend_name=backend_name, default_timer_sec=default_timer_sec
    )

    idx = 0
    last_block_id = ""
    saved_history: List[Tuple[int, List[str]]] = []
    flash_until = 0.0
    status_msg = ""
    status_until = 0.0
    countdown_target_ts: Optional[float] = None

    print("Controls: [SPACE] Capture | [T] Timed Capture | [M] Menu | [R] Reset Cam | [D] Win Driver | [B] Undo | [S] Skip | [N] Skip Block | [Q] Quit\n")

    def _save_current_shot(frame_to_save, h_val, w_val, target_fn, bbox_val, lms_val, sharp_val):
        nonlocal idx, flash_until, status_msg, status_until
        img_path = os.path.join(session_dir, target_fn)
        cv2.imwrite(img_path, frame_to_save)
        created = [img_path]
        if labeler and labeler.enabled:
            created.append(labeler.save_labelme_json(img_path, h_val, w_val, person_id, bbox_val, lms_val))
        saved_history.append((idx, created))
        print(f"  [Saved {len(saved_history):3d}] {target_fn} (sharp={sharp_val:.0f})")
        flash_until = time.time() + 0.10
        status_msg = f"Saved: {target_fn}"
        status_until = time.time() + 1.5
        idx += 1

    try:
        while idx < len(plan):
            ret, raw_frame = cap.read()
            if not ret or raw_frame is None:
                print("[Camera] Failed to read frame.")
                break

            settings_menu.render()

            frame = cv2.flip(raw_frame, 1)
            h, w = frame.shape[:2]
            shot = plan[idx]

            if shot.block_id != last_block_id:
                last_block_id = shot.block_id
                status_msg = f"NEW SETUP BLOCK -> {shot.hierarchy_path}"
                status_until = time.time() + 4.0

            role_val = shot.role_override or default_role
            prefix_8 = f"{person_id}_{role_val}_{shot.live}_{shot.pose}_{shot.light}_{shot.dist}_{shot.occ}_{shot.deg}"
            seq_num = next_available_seq(session_dir, prefix_8)
            target_filename = f"{prefix_8}_{seq_num:02d}.png"

            det_res = labeler.detect_primary_face(frame) if (labeler and labeler.enabled) else None
            bbox = det_res[0] if det_res else None
            lms = det_res[1] if det_res else None
            sharpness = compute_sharpness(frame, bbox)

            now = time.time()
            if countdown_target_ts is not None and now >= countdown_target_ts:
                countdown_target_ts = None
                _save_current_shot(frame, h, w, target_filename, bbox, lms, sharpness)
                continue

            vis = frame.copy()
            if bbox is not None and lms is not None:
                x1, y1, x2, y2 = bbox.astype(int)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 0), 2)
                for (lx, ly) in lms.astype(int):
                    cv2.circle(vis, (lx, ly), 3, (0, 255, 255), -1)

            max_text_w = max(320, w - 32)
            font = cv2.FONT_HERSHEY_SIMPLEX
            pct = (idx / max(1, len(plan))) * 100.0
            header_lines = wrap_text_lines(
                f"SHOT {idx + 1}/{len(plan)} ({pct:4.1f}%) | {shot.hierarchy_path}", max_text_w, font, 0.60, 2
            )
            instr_lines = wrap_text_lines(shot.instruction, max_text_w, font, 0.54, 1)
            file_lines = wrap_text_lines(f"Next File: {target_filename}", max_text_w, font, 0.46, 1)

            sharp_color = (0, 230, 0) if sharpness >= 45.0 else (0, 140, 255)
            sharp_label = "SHARP" if sharpness >= 45.0 else "BLURRY"
            timer_tag = f"Timer:{settings_menu.timer_seconds}s" + ("(ON)" if settings_menu.space_uses_timer else "(T)")
            win_hint = " | [D] WinDriver" if IS_WINDOWS else ""
            ctrl_lines = wrap_text_lines(
                f"[SPACE] Cap | [T] {timer_tag} | [M] Menu | [R] ResetCam{win_hint} | [B] Undo | [S] Skip | [N] SkipBlk | [Q] Quit || Focus:{sharp_label}({sharpness:.0f})",
                max_text_w, font, 0.44, 1
            )

            hud_h = 18 + len(header_lines) * 26 + len(instr_lines) * 24 + len(file_lines) * 22 + len(ctrl_lines) * 22 + 10
            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (w, hud_h), (20, 20, 20), -1)
            vis = cv2.addWeighted(overlay, 0.76, vis, 0.24, 0)

            y_cur = 28
            for line in header_lines:
                cv2.putText(vis, line, (16, y_cur), font, 0.60, (80, 255, 120), 2)
                y_cur += 26
            for line in instr_lines:
                cv2.putText(vis, line, (16, y_cur), font, 0.54, (255, 255, 255), 1)
                y_cur += 24
            for line in file_lines:
                cv2.putText(vis, line, (16, y_cur), font, 0.46, (180, 220, 255), 1)
                y_cur += 22
            for line in ctrl_lines:
                cv2.putText(vis, line, (16, y_cur), font, 0.44, sharp_color, 1)
                y_cur += 22

            if countdown_target_ts is not None:
                rem = max(0.0, countdown_target_ts - now)
                cd_text = f"{int(np.ceil(rem))}"
                (tw, th), _ = cv2.getTextSize(cd_text, font, 4.5, 8)
                cx, cy = (w - tw) // 2, (h + th) // 2
                cv2.putText(vis, cd_text, (cx + 4, cy + 4), font, 4.5, (0, 0, 0), 12)
                cv2.putText(vis, cd_text, (cx, cy), font, 4.5, (0, 230, 255), 8)
                cv2.putText(
                    vis,
                    "Step into position... ([B] to cancel)",
                    (max(16, w // 2 - 190), min(h - 50, cy + 55)),
                    font, 0.65, (0, 230, 255), 2,
                )

            if now < status_until and status_msg:
                cv2.rectangle(vis, (0, h - 42), (w, h), (30, 30, 30), -1)
                cv2.putText(vis, status_msg, (16, h - 14), font, 0.58, (0, 255, 255), 2)

            if now < flash_until:
                vis = np.clip(vis.astype(np.int32) + 80, 0, 255).astype(np.uint8)

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord("m"):
                settings_menu.toggle()

            elif key == ord("r"):
                settings_menu.reset_camera_defaults()
                status_msg = "Camera reset to system factory defaults."
                status_until = time.time() + 2.0

            elif key == ord("d") and IS_WINDOWS:
                settings_menu.open_windows_driver_dialog()

            elif key == ord("t"):
                if settings_menu.timer_seconds > 0:
                    countdown_target_ts = time.time() + settings_menu.timer_seconds
                    status_msg = f"Timer started: {settings_menu.timer_seconds}s..."
                    status_until = time.time() + 1.5
                else:
                    _save_current_shot(frame, h, w, target_filename, bbox, lms, sharpness)

            elif key == 32:
                if settings_menu.space_uses_timer and settings_menu.timer_seconds > 0:
                    countdown_target_ts = time.time() + settings_menu.timer_seconds
                else:
                    countdown_target_ts = None
                    _save_current_shot(frame, h, w, target_filename, bbox, lms, sharpness)

            elif key == ord("s"):
                countdown_target_ts = None
                idx += 1

            elif key == ord("n"):
                countdown_target_ts = None
                cur_block = shot.block_id
                skipped = 0
                while idx < len(plan) and plan[idx].block_id == cur_block:
                    idx += 1
                    skipped += 1
                status_msg = f"Skipped block '{cur_block}' ({skipped} shots)"
                status_until = time.time() + 2.5
                print(f"  [Skip Block] {cur_block} ({skipped} shots)")

            elif key == ord("b"):
                if countdown_target_ts is not None:
                    countdown_target_ts = None
                    status_msg = "Timer cancelled."
                    status_until = time.time() + 1.5
                elif saved_history:
                    prev_idx, prev_files = saved_history.pop()
                    for pf in prev_files:
                        if os.path.exists(pf):
                            os.remove(pf)
                    idx = prev_idx
                    status_msg = f"Deleted & Undid: {os.path.basename(prev_files[0])}"
                    status_until = time.time() + 2.0
                    print(f"  [Undo] Deleted {os.path.basename(prev_files[0])} (+ JSON if present)")

    finally:
        settings_menu.close()
        cap.release()
        cv2.destroyAllWindows()

    all_saved_files = [f for _, flist in saved_history for f in flist]
    if all_saved_files:
        zip_path = os.path.join(out_root, f"{person_id}_{mode}_bundle.zip")
        package_zip(all_saved_files, zip_path)
        print(f"\n[Done] Captured {len(saved_history)} photo(s) in '{session_dir}'.")
        print(f"[Share] Send '{zip_path}' (lossless PNG + LabelMe JSON).")
    else:
        print("\n[Done] No images were captured.")


# ==============================================================================
# 7. CLI ENTRY POINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Hierarchical Ratio-Based Face Dataset Collector (Auto 9-Field Naming + LabelMe JSON)"
    )
    parser.add_argument("--person-id", type=str, default=None, help="Person ID (e.g. p02, p03)")
    parser.add_argument("--role", choices=["knw", "unk"], default=None, help="Role: 'knw' (enrolled) or 'unk' (impostor)")
    parser.add_argument("--mode", choices=["real", "spoof", "both"], default="both", help="Capture branch (default: both)")
    parser.add_argument("--target-total", type=int, default=160, help="Target total images per person (default: 160)")
    parser.add_argument("--real-ratio", type=float, default=0.75, help="Ratio of REAL images (default: 0.75)")
    parser.add_argument("--spoof-ratio", type=float, default=0.25, help="Ratio of SPOOF images (default: 0.25)")
    parser.add_argument("--plan-only", action="store_true", help="Print hierarchical shot allocation table and exit")
    parser.add_argument("--out-dir", type=str, default="./collected_data", help="Root output directory")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--win-width", type=int, default=1440, help="Display window width in pixels (default: 1440)")
    parser.add_argument("--win-height", type=int, default=810, help="Display window height in pixels (default: 810)")
    parser.add_argument("--timer", type=int, default=5, help="Default self-timer delay in seconds (default: 5)")
    parser.add_argument("--no-auto-label", action="store_true", help="Disable live SCRFD LabelMe JSON generation")
    parser.add_argument("--det-pack", type=str, default="buffalo_l", help="InsightFace pack for auto-labeling")
    args = parser.parse_args()

    cfg = RatioConfig(
        target_total=args.target_total,
        top_level={"real": args.real_ratio, "spoof": args.spoof_ratio},
    )

    if args.plan_only:
        plan = build_hierarchical_plan(cfg, mode=args.mode, include_gallery=True)
        print_plan_summary(plan, cfg)
        return

    person_id = args.person_id or (input("Enter Person ID (e.g. p02, p03): ").strip() or "p02")
    role = args.role
    if not role:
        role_in = input("Enter Role - 'knw' (enrolled) or 'unk' (impostor) [default: knw]: ").strip().lower()
        role = role_in if role_in in ("knw", "unk") else "knw"

    run_collector(
        person_id=person_id,
        default_role=role,
        mode=args.mode,
        cfg=cfg,
        out_root=args.out_dir,
        camera_id=args.camera,
        auto_label=not args.no_auto_label,
        det_pack=args.det_pack,
        win_width=args.win_width,
        win_height=args.win_height,
        default_timer_sec=args.timer,
    )


if __name__ == "__main__":
    main()