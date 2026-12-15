#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Google Colab Fine-Tuning Script for RepGhostFAS (Anti-Spoofing)
===============================================================
Reads `04_manifests/train_fas.json` and `04_manifests/val_manifest.json` generated
by `merge_and_split_dataset.py`, fine-tunes `timm/repghostnet_050.in1k` with
local-camera oversampling (`WeightedRandomSampler`), evaluates ISO/IEC 30107-3
(APCER / BPCER / ACER) every epoch, structurally re-parameterizes the best model
for edge deployment, and exports BOTH `.pth` and `.onnx` (ready for Jetson Nano FP16).

Install on Google Colab:
    !pip install -q timm onnx onnxruntime-gpu opencv-python-headless

Usage on Google Colab:
    !python train_repghostfas.py \
      --train-manifest ./dataset_root/04_manifests/train_fas.json \
      --val-manifest   ./dataset_root/04_manifests/val_manifest.json \
      --out-dir        ./weights/repghostfas \
      --epochs 20 --batch-size 32 --lr 3e-4
"""

import os
import json
import math
import random
import inspect
import argparse
from collections import defaultdict
from typing import Dict, List, Any, Tuple

import cv2
import numpy as np
from PIL import Image
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm


# ==============================================================================
# 1. FAS CONTEXT CROPPER & SAFE ANTI-SPOOFING AUGMENTATIONS
# ==============================================================================

def crop_with_scale(
    frame_bgr: np.ndarray,
    bbox: List[float],
    scale_factor: float = 2.7,
    out_hw: Tuple[int, int] = (112, 112),
    jitter: float = 0.0,
    bezel_free_prob: float = 0.0,
) -> np.ndarray:
    """
    Extracts the 2.7x context-expanded face patch (matching `RepGhostFAS._crop_with_scale`
    in `main.py` and `benchmark_pipeline.py`), using `INTER_AREA` when downsampling and
    optional tight full-bleed crops (`bezel_free_prob`) during training to break screen-bezel shortcuts.
    """
    src_h, src_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

    if jitter > 0.0:
        if bezel_free_prob > 0.0 and random.random() < bezel_free_prob:
            scale_factor = random.uniform(1.30, 1.95)
        else:
            scale_factor = scale_factor * random.uniform(max(0.5, 1.0 - jitter), 1.0 + jitter)
        dx = random.uniform(-0.15, 0.15) * bw
        dy = random.uniform(-0.15, 0.15) * bh
    else:
        dx, dy = 0.0, 0.0

    scale = min((src_h - 1) / bh, (src_w - 1) / bw, scale_factor)
    nw, nh = bw * scale, bh * scale
    cx, cy = x1 + 0.5 * bw + dx, y1 + 0.5 * bh + dy

    nx1 = max(0, int(cx - 0.5 * nw))
    ny1 = max(0, int(cy - 0.5 * nh))
    nx2 = min(src_w - 1, int(cx + 0.5 * nw))
    ny2 = min(src_h - 1, int(cy + 0.5 * nh))

    crop = frame_bgr[ny1 : ny2 + 1, nx1 : nx2 + 1]
    if crop.size == 0:
        return np.zeros((out_hw[0], out_hw[1], 3), dtype=np.uint8)
    interp = cv2.INTER_AREA if (crop.shape[0] > out_hw[0] or crop.shape[1] > out_hw[1]) else cv2.INTER_LINEAR
    return cv2.resize(crop, (out_hw[1], out_hw[0]), interpolation=interp)


def crop_native_patch(
    frame_bgr: np.ndarray,
    bbox: List[float],
    out_hw: Tuple[int, int] = (112, 112),
    jitter_px: int = 0,
) -> np.ndarray:
    """
    Extracts an unresized 1:1 native-pixel patch around the face center so optical blur,
    sensor noise residual, and subpixel screen grid cues survive intact.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return np.zeros((out_hw[0], out_hw[1], 3), dtype=np.uint8)

    src_h, src_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    if jitter_px > 0:
        cx += random.randint(-jitter_px, jitter_px)
        cy += random.randint(-jitter_px, jitter_px)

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
    return img[py1 : py1 + out_h, px1 : px1 + out_w].copy()


def _adjust_hsv(rgb: np.ndarray, s_scale: float, h_shift: float) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + h_shift) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_scale, 0.0, 255.0)
    return cv2.cvtColor(np.clip(hsv, 0.0, 255.0).astype(np.uint8), cv2.COLOR_HSV2RGB)


def apply_fas_safe_augmentation_pair(
    ctx_rgb: np.ndarray,
    nat_rgb: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Paired augmentations safe for Dual-Scale Anti-Spoofing:
      - Identical flip, +-20 deg rotation, HSV saturation/hue jitter, gamma,
        brightness/contrast, and RGB white-balance gains across context & native patches.
      - Border erasing (10-18% edge patch) applied ONLY to `ctx_rgb`.
      - Deliberately AVOIDS blur and JPEG compression so micro-texture cues remain truthful.
    """
    c_out = ctx_rgb.copy()
    n_out = nat_rgb.copy() if nat_rgb is not None else None
    h, w = c_out.shape[:2]

    if random.random() < 0.5:
        c_out = cv2.flip(c_out, 1)
        if n_out is not None:
            n_out = cv2.flip(n_out, 1)

    if random.random() < 0.45:
        angle = random.uniform(-20.0, 20.0)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        c_out = cv2.warpAffine(c_out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if n_out is not None:
            nh, nw = n_out.shape[:2]
            Mn = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, 1.0)
            n_out = cv2.warpAffine(n_out, Mn, (nw, nh), borderMode=cv2.BORDER_REPLICATE)

    # HSV saturation & hue jitter (breaks desaturated vs hyper-saturated spoof shortcuts)
    if random.random() < 0.80:
        s_scale = random.uniform(0.45, 2.50)
        h_shift = random.uniform(-22.0, 22.0)
        c_out = _adjust_hsv(c_out, s_scale, h_shift)
        if n_out is not None:
            n_out = _adjust_hsv(n_out, s_scale, h_shift)

    # Strong illumination / gamma shift for low-light and backlight robustness
    if random.random() < 0.75:
        gamma = random.uniform(0.45, 2.10)
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        c_out = cv2.LUT(c_out, lut)
        if n_out is not None:
            n_out = cv2.LUT(n_out, lut)

    if random.random() < 0.60:
        alpha = random.uniform(0.70, 1.35)
        beta = random.uniform(-28, 28)
        c_out = np.clip(c_out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if n_out is not None:
            n_out = np.clip(n_out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # Per-channel RGB white-balance / color-temperature jitter
    if random.random() < 0.65:
        gains = np.array(
            [random.uniform(0.82, 1.18), random.uniform(0.82, 1.18), random.uniform(0.82, 1.18)],
            dtype=np.float32,
        )[None, None, :]
        c_out = np.clip(c_out.astype(np.float32) * gains, 0, 255).astype(np.uint8)
        if n_out is not None:
            n_out = np.clip(n_out.astype(np.float32) * gains, 0, 255).astype(np.uint8)

    # Mild border/edge erasing (10-18% patch) away from center face (context stream only)
    if random.random() < 0.20:
        eh = int(h * random.uniform(0.10, 0.18))
        ew = int(w * random.uniform(0.10, 0.18))
        edge = random.choice(["top", "bottom", "left", "right"])
        if edge == "top":
            ey, ex = 0, random.randint(0, max(0, w - ew))
        elif edge == "bottom":
            ey, ex = h - eh, random.randint(0, max(0, w - ew))
        elif edge == "left":
            ey, ex = random.randint(0, max(0, h - eh)), 0
        else:
            ey, ex = random.randint(0, max(0, h - eh)), w - ew
        mean_col = c_out.mean(axis=(0, 1)).astype(np.uint8)
        c_out[ey : ey + eh, ex : ex + ew] = mean_col

    return c_out, n_out


# ==============================================================================
# 2. PYTORCH DATASETS (TRAIN + ISO VAL)
# ==============================================================================

class FASTrainDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        input_size: int = 112,
        crop_scale: float = 2.7,
        local_ratio: float = 0.40,
        in_chans: int = 6,
    ):
        self.base_dir = os.path.dirname(os.path.abspath(manifest_path))
        self.input_size = input_size
        self.crop_scale = crop_scale
        self.in_chans = in_chans

        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.samples = data["samples"]

        # Hierarchical domain + user + real/spoof + PAI/resolution balanced sampling weights
        local_pids = sorted({s["person_id"] for s in self.samples if s.get("source") == "local"})
        has_pub = any(s.get("source") != "local" for s in self.samples)

        eff_local_ratio = local_ratio if (local_pids and has_pub) else (1.0 if local_pids else 0.0)
        pub_ratio = 1.0 - eff_local_ratio

        counts: Dict[Tuple[str, str, bool, str], int] = defaultdict(int)
        local_pais_by_pid: Dict[str, set] = defaultdict(set)
        pub_pais = set()
        sample_keys: List[Tuple[str, str, bool, str]] = []

        for s in self.samples:
            src = s.get("source", "fas_pub")
            pid = s["person_id"] if src == "local" else "pub"
            is_real = bool(s["is_real"])
            pai = s.get("spoof_type", "unknown") if not is_real else "none"
            if (not is_real) and src != "local":
                img_p = os.path.normpath(os.path.join(self.base_dir, s["file_path"]))
                try:
                    with Image.open(img_p) as im:
                        w, h = im.size
                    if (w, h) in ((480, 640), (640, 480)):
                        pai = "vga_spoof"
                except Exception:
                    pass
            key = (src, pid, is_real, pai)
            sample_keys.append(key)
            counts[key] += 1
            if not is_real:
                if src == "local":
                    local_pais_by_pid[pid].add(pai)
                else:
                    pub_pais.add(pai)

        has_pub_vga = ("vga_spoof" in pub_pais) and (len(pub_pais) > 1)
        non_vga_pub_pais = [p for p in pub_pais if p != "vga_spoof"]

        self.sample_weights: List[float] = []
        for key in sample_keys:
            src, pid, is_real, pai = key
            cnt = max(1, counts[key])

            if src == "local":
                per_user_w = eff_local_ratio / max(1, len(local_pids))
                cls_budget = per_user_w * 0.5
                if is_real:
                    total_bucket_w = cls_budget
                else:
                    total_bucket_w = cls_budget / max(1, len(local_pais_by_pid[pid]))
            else:
                cls_budget = pub_ratio * 0.5
                if is_real:
                    total_bucket_w = cls_budget
                elif has_pub_vga:
                    if pai == "vga_spoof":
                        total_bucket_w = cls_budget * 0.35
                    else:
                        total_bucket_w = (cls_budget * 0.65) / max(1, len(non_vga_pub_pais))
                else:
                    total_bucket_w = cls_budget / max(1, len(pub_pais))

            self.sample_weights.append(total_bucket_w / cnt)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        s = self.samples[idx]
        img_path = os.path.normpath(os.path.join(self.base_dir, s["file_path"]))
        img = cv2.imread(img_path)
        if img is None:
            ctx_bgr = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            nat_bgr = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8) if self.in_chans == 6 else None
        else:
            ctx_bgr = crop_with_scale(
                img, s["bbox"], scale_factor=self.crop_scale,
                out_hw=(self.input_size, self.input_size), jitter=0.22, bezel_free_prob=0.45,
            )
            nat_bgr = (
                crop_native_patch(img, s["bbox"], out_hw=(self.input_size, self.input_size), jitter_px=16)
                if self.in_chans == 6 else None
            )

        ctx_rgb = cv2.cvtColor(ctx_bgr, cv2.COLOR_BGR2RGB)
        nat_rgb = cv2.cvtColor(nat_bgr, cv2.COLOR_BGR2RGB) if nat_bgr is not None else None
        ctx_rgb, nat_rgb = apply_fas_safe_augmentation_pair(ctx_rgb, nat_rgb)

        ctx_t = torch.from_numpy(ctx_rgb).permute(2, 0, 1).float().div(255.0)
        if self.in_chans == 6 and nat_rgb is not None:
            nat_t = torch.from_numpy(nat_rgb).permute(2, 0, 1).float().div(255.0)
            tensor = torch.cat([ctx_t, nat_t], dim=0)
        else:
            tensor = ctx_t

        label = 1 if s["is_real"] else 0  # 1 = Real, 0 = Spoof (matches RepGhostFAS class index)
        return tensor, label


class FASValDataset(Dataset):
    """Reads `val_manifest.json` (filtering `use_for_fas == True`) for ISO/IEC 30107-3 evaluation."""

    def __init__(
        self,
        val_manifest_path: str,
        input_size: int = 112,
        crop_scale: float = 2.7,
        in_chans: int = 6,
    ):
        self.base_dir = os.path.dirname(os.path.abspath(val_manifest_path))
        self.input_size = input_size
        self.crop_scale = crop_scale
        self.in_chans = in_chans
        self.items: List[Dict[str, Any]] = []

        with open(val_manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for sample in data.get("samples", []):
            if not sample.get("conditions", {}).get("use_for_fas", True):
                continue
            for face in sample.get("faces", []):
                self.items.append({
                    "file_path": sample["file_path"],
                    "source": sample.get("source", "unknown"),
                    "bbox": face["bbox"],
                    "is_real": face["is_real"],
                    "spoof_type": face.get("spoof_type", "unknown"),
                })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str, str]:
        it = self.items[idx]
        img_path = os.path.normpath(os.path.join(self.base_dir, it["file_path"]))
        img = cv2.imread(img_path)
        if img is None:
            ctx_bgr = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            nat_bgr = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8) if self.in_chans == 6 else None
        else:
            ctx_bgr = crop_with_scale(
                img, it["bbox"], scale_factor=self.crop_scale,
                out_hw=(self.input_size, self.input_size), jitter=0.0,
            )
            nat_bgr = (
                crop_native_patch(img, it["bbox"], out_hw=(self.input_size, self.input_size), jitter_px=0)
                if self.in_chans == 6 else None
            )

        ctx_rgb = cv2.cvtColor(ctx_bgr, cv2.COLOR_BGR2RGB)
        ctx_t = torch.from_numpy(ctx_rgb).permute(2, 0, 1).float().div(255.0)
        if self.in_chans == 6 and nat_bgr is not None:
            nat_rgb = cv2.cvtColor(nat_bgr, cv2.COLOR_BGR2RGB)
            nat_t = torch.from_numpy(nat_rgb).permute(2, 0, 1).float().div(255.0)
            tensor = torch.cat([ctx_t, nat_t], dim=0)
        else:
            tensor = ctx_t

        label = 1 if it["is_real"] else 0
        return tensor, label, it["spoof_type"], it["source"]


# ==============================================================================
# 3. ISO/IEC 30107-3 VALIDATION (APCER / BPCER / ACER)
# ==============================================================================

@torch.inference_mode()
def evaluate_iso_fas(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    real_scores: List[float] = []
    spoof_by_pai: Dict[str, List[float]] = defaultdict(list)
    by_src: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"real": [], "spoof": []})

    for tensors, labels, pais, srcs in loader:
        tensors = tensors.to(device)
        probs = F.softmax(model(tensors), dim=1)[:, 1].cpu().numpy()
        for p, y, pai, src in zip(probs, labels.numpy(), pais, srcs):
            val = float(p)
            if int(y) == 1:
                real_scores.append(val)
                by_src[str(src)]["real"].append(val)
            else:
                spoof_by_pai[str(pai)].append(val)
                by_src[str(src)]["spoof"].append(val)

    if not real_scores or not spoof_by_pai:
        return {"best_acer": 1.0, "apcer": 1.0, "bpcer": 1.0, "best_thresh": 0.5, "margin": -1.0, "per_src": {}}

    candidates = []
    for th in np.linspace(0.05, 0.95, 181):
        bpcer = sum(1 for s in real_scores if s < th) / len(real_scores)
        apcer = max(
            sum(1 for s in sc if s >= th) / max(1, len(sc))
            for sc in spoof_by_pai.values()
        )
        acer = 0.5 * (apcer + bpcer)
        candidates.append((float(th), acer, apcer, bpcer))

    min_acer = min(c[1] for c in candidates)
    near = [c for c in candidates if c[1] <= min_acer + 1e-9]
    min_apcer = min(c[2] for c in near)
    best_tied = [c for c in near if c[2] <= min_apcer + 1e-9]
    best_th, best_acer, best_apcer, best_bpcer = best_tied[len(best_tied) // 2]

    all_spoofs = [s for sc in spoof_by_pai.values() for s in sc]
    margin = float(np.percentile(real_scores, 10) - np.percentile(all_spoofs, 90))
    pai_apcer = {
        pai: round(sum(1 for s in sc if s >= best_th) / max(1, len(sc)), 4)
        for pai, sc in sorted(spoof_by_pai.items())
    }
    per_src = {}
    for src, d in sorted(by_src.items()):
        sb = sum(1 for s in d["real"] if s < best_th) / max(1, len(d["real"])) if d["real"] else 0.0
        sa = sum(1 for s in d["spoof"] if s >= best_th) / max(1, len(d["spoof"])) if d["spoof"] else 0.0
        per_src[src] = (round(sb, 4), round(sa, 4))

    return {
        "best_acer": round(best_acer, 4),
        "apcer": round(best_apcer, 4),
        "bpcer": round(best_bpcer, 4),
        "best_thresh": round(best_th, 3),
        "margin": round(margin, 4),
        "pai_apcer": pai_apcer,
        "per_src": per_src,
    }


# ==============================================================================
# 4. TRAINING LOOP, STRUCTURAL RE-PARAMETERIZATION & ONNX EXPORT
# ==============================================================================

def train(args):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    train_ds = FASTrainDataset(
        args.train_manifest,
        input_size=args.input_size,
        crop_scale=args.crop_scale,
        local_ratio=args.local_ratio,
        in_chans=args.in_chans,
    )
    val_ds = FASValDataset(
        args.val_manifest,
        input_size=args.input_size,
        crop_scale=args.crop_scale,
        in_chans=args.in_chans,
    )

    n_epoch_samples = args.samples_per_epoch if args.samples_per_epoch > 0 else len(train_ds)
    print(
        f"[Data] Train FAS items: {len(train_ds)} (samples/epoch={n_epoch_samples}, "
        f"local_ratio={args.local_ratio}, in_chans={args.in_chans}) | Val FAS: {len(val_ds)} | Device: {device}"
    )

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(train_ds.sample_weights),
        num_samples=n_epoch_samples,
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    # Load pretrained RepGhostNet-0.5x backbone (3-ch or Dual-Scale 6-ch RepGhostFAS)
    model = timm.create_model(
        "repghostnet_050.in1k",
        pretrained=True,
        num_classes=2,
        in_chans=args.in_chans,
        drop_rate=args.drop_rate,
    ).to(device)

    # Label-smoothed CrossEntropy prevents overconfident spoof logits
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = (999.0, 999.0, -999.0)  # (best_acer, best_apcer, -margin)
    best_train_ckpt = os.path.join(args.out_dir, "repghostfas_best_unfused.pth")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * x.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        metrics = evaluate_iso_fas(model, val_loader, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | Loss: {train_loss:.4f} | TrainAcc: {train_acc * 100:5.1f}% | "
            f"Val ACER: {metrics['best_acer'] * 100:5.2f}% (APCER={metrics['apcer'] * 100:5.2f}%, "
            f"BPCER={metrics['bpcer'] * 100:5.2f}% @ th={metrics['best_thresh']}, margin={metrics['margin']:+.3f}) | "
            f"PAI={metrics['pai_apcer']} | Src(BPCER,APCER)={metrics['per_src']}"
        )

        cur_score = (metrics["best_acer"], metrics["apcer"], -metrics["margin"])
        if cur_score < best_score:
            best_score = cur_score
            torch.save(model.state_dict(), best_train_ckpt)

    # --------------------------------------------------------------------------
    # STRUCTURAL RE-PARAMETERIZATION & EDGE EXPORT (.pth + .onnx)
    # --------------------------------------------------------------------------
    print(f"\n[Export] Loading best checkpoint (Val ACER={best_score[0] * 100:.2f}%, APCER={best_score[1] * 100:.2f}%)...")
    model.load_state_dict(torch.load(best_train_ckpt, map_location=device))
    model.eval()

    pth_out = os.path.join(args.out_dir, "repghostfas_finetuned.pth")
    torch.save({
        "state_dict": model.state_dict(),
        "in_chans": args.in_chans,
        "input_size": args.input_size,
    }, pth_out)
    print(f"[Export] Saved PyTorch checkpoint (in_chans={args.in_chans}) -> {pth_out}")

    # Fuse RepGhost parallel BatchNorm branches for TensorRT FP16 on Jetson Nano
    deploy_model = timm.utils.reparameterize_model(model).to("cpu").eval()
    onnx_out = os.path.join(args.out_dir, "repghostfas_finetuned.onnx")
    data_sidecar = onnx_out + ".data"
    if os.path.exists(data_sidecar):
        os.remove(data_sidecar)

    dummy = torch.randn(1, args.in_chans, args.input_size, args.input_size)
    export_sig = inspect.signature(torch.onnx.export).parameters
    export_kwargs: Dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "opset_version": 14,
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
    }
    if "dynamo" in export_sig:
        export_kwargs["dynamo"] = False
    if "external_data" in export_sig:
        export_kwargs["external_data"] = False
    torch.onnx.export(deploy_model, dummy, onnx_out, **export_kwargs)
    onnx_model = onnx.load(onnx_out)
    onnx.checker.check_model(onnx_model)
    assert not os.path.exists(data_sidecar), f"Unexpected external sidecar created: {data_sidecar}"

    # Verify numerical parity between PyTorch and ONNX Runtime
    with torch.inference_mode():
        pt_logits = deploy_model(dummy).numpy()
    ort_sess = ort.InferenceSession(onnx_out, providers=["CPUExecutionProvider"])
    ort_logits = ort_sess.run(["logits"], {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    assert max_diff < 5e-4, f"ONNX parity check failed: max_diff={max_diff}"
    print(f"[Export] Exported single-file ONNX ({os.path.getsize(onnx_out) / 1024:.1f} KB, max_diff={max_diff:.2e}) -> {onnx_out}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune RepGhostFAS on Local + Public Full-Frame Manifests")
    parser.add_argument("--train-manifest", type=str, required=True, help="Path to 04_manifests/train_fas.json")
    parser.add_argument("--val-manifest", type=str, required=True, help="Path to 04_manifests/val_manifest.json")
    parser.add_argument("--out-dir", type=str, default="./weights/repghostfas", help="Output directory")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--input-size", type=int, default=112)
    parser.add_argument("--in-chans", type=int, default=6, choices=[3, 6], help="Input channels (3=context only, 6=context+1:1 native patch)")
    parser.add_argument("--drop-rate", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--crop-scale", type=float, default=2.7)
    parser.add_argument("--local-ratio", type=float, default=0.25, help="Target sampling ratio for local webcam samples")
    parser.add_argument("--samples-per-epoch", type=int, default=1400, help="Weighted samples drawn per epoch")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()