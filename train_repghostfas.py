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
import argparse
from collections import defaultdict
from typing import Dict, List, Any, Tuple

import cv2
import numpy as np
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
) -> np.ndarray:
    """
    Extracts the 2.7x context-expanded face patch (matching `RepGhostFAS._crop_with_scale`
    in `laptop_face_recognition_demo.py` and `benchmark_pipeline.py`).
    """
    src_h, src_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

    if jitter > 0.0:
        scale_factor = scale_factor * random.uniform(1.0 - jitter, 1.0 + jitter)
        dx = random.uniform(-jitter, jitter) * bw
        dy = random.uniform(-jitter, jitter) * bh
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
    return cv2.resize(crop, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)


def apply_fas_safe_augmentation(rgb: np.ndarray) -> np.ndarray:
    """
    Online augmentations safe for Anti-Spoofing:
      - Random Horizontal Flip (preserves surface texture & screen moiré)
      - Random Gamma & Brightness/Contrast (adapts to `low` and `back` lighting)
      - Deliberately AVOIDS strong blur/JPEG compression so real faces don't look like spoofs.
    """
    out = rgb.copy()
    if random.random() < 0.5:
        out = cv2.flip(out, 1)

    # Mild illumination / gamma shift for low-light and backlight robustness
    if random.random() < 0.6:
        gamma = random.uniform(0.65, 1.55)
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)

    if random.random() < 0.5:
        alpha = random.uniform(0.85, 1.18)  # contrast
        beta = random.uniform(-18, 18)      # brightness
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return out


# ==============================================================================
# 2. PYTORCH DATASETS (TRAIN + ISO VAL)
# ==============================================================================

class FASTrainDataset(Dataset):
    def __init__(self, manifest_path: str, input_size: int = 112, crop_scale: float = 2.7):
        self.base_dir = os.path.dirname(os.path.abspath(manifest_path))
        self.input_size = input_size
        self.crop_scale = crop_scale

        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.samples = data["samples"]

        # Class-balanced + local-camera oversampling weights
        n_real = sum(1 for s in self.samples if s["is_real"])
        n_spoof = sum(1 for s in self.samples if not s["is_real"])
        real_cls_w = 1.0 / max(1, n_real)
        spoof_cls_w = 1.0 / max(1, n_spoof)

        self.sample_weights: List[float] = []
        for s in self.samples:
            domain_w = float(s.get("sample_weight", 1.0))
            cls_w = real_cls_w if s["is_real"] else spoof_cls_w
            self.sample_weights.append(domain_w * cls_w)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        s = self.samples[idx]
        img_path = os.path.normpath(os.path.join(self.base_dir, s["file_path"]))
        img = cv2.imread(img_path)
        if img is None:
            patch = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        else:
            patch = crop_with_scale(
                img, s["bbox"], scale_factor=self.crop_scale,
                out_hw=(self.input_size, self.input_size), jitter=0.12
            )

        rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        rgb = apply_fas_safe_augmentation(rgb)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
        label = 1 if s["is_real"] else 0  # 1 = Real, 0 = Spoof (matches RepGhostFAS class index)
        return tensor, label


class FASValDataset(Dataset):
    """Reads `val_manifest.json` (filtering `use_for_fas == True`) for ISO/IEC 30107-3 evaluation."""

    def __init__(self, val_manifest_path: str, input_size: int = 112, crop_scale: float = 2.7):
        self.base_dir = os.path.dirname(os.path.abspath(val_manifest_path))
        self.input_size = input_size
        self.crop_scale = crop_scale
        self.items: List[Dict[str, Any]] = []

        with open(val_manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for sample in data.get("samples", []):
            if not sample.get("conditions", {}).get("use_for_fas", True):
                continue
            for face in sample.get("faces", []):
                self.items.append({
                    "file_path": sample["file_path"],
                    "bbox": face["bbox"],
                    "is_real": face["is_real"],
                    "spoof_type": face.get("spoof_type", "unknown"),
                })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        it = self.items[idx]
        img_path = os.path.normpath(os.path.join(self.base_dir, it["file_path"]))
        img = cv2.imread(img_path)
        if img is None:
            patch = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        else:
            patch = crop_with_scale(
                img, it["bbox"], scale_factor=self.crop_scale,
                out_hw=(self.input_size, self.input_size), jitter=0.0
            )
        rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
        label = 1 if it["is_real"] else 0
        return tensor, label, it["spoof_type"]


# ==============================================================================
# 3. ISO/IEC 30107-3 VALIDATION (APCER / BPCER / ACER)
# ==============================================================================

@torch.inference_mode()
def evaluate_iso_fas(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    real_scores: List[float] = []
    spoof_by_pai: Dict[str, List[float]] = defaultdict(list)

    for tensors, labels, pais in loader:
        tensors = tensors.to(device)
        probs = F.softmax(model(tensors), dim=1)[:, 1].cpu().numpy()
        for p, y, pai in zip(probs, labels.numpy(), pais):
            if int(y) == 1:
                real_scores.append(float(p))
            else:
                spoof_by_pai[str(pai)].append(float(p))

    if not real_scores or not spoof_by_pai:
        return {"best_acer": 1.0, "apcer": 1.0, "bpcer": 1.0, "best_thresh": 0.5}

    best_acer, best_apcer, best_bpcer, best_th = 1.0, 1.0, 1.0, 0.5
    for th in np.linspace(0.10, 0.90, 81):
        bpcer = sum(1 for s in real_scores if s < th) / len(real_scores)
        apcer = max(
            sum(1 for s in sc if s >= th) / max(1, len(sc))
            for sc in spoof_by_pai.values()
        )
        acer = 0.5 * (apcer + bpcer)
        if acer < best_acer:
            best_acer, best_apcer, best_bpcer, best_th = acer, apcer, bpcer, float(th)

    return {
        "best_acer": round(best_acer, 4),
        "apcer": round(best_apcer, 4),
        "bpcer": round(best_bpcer, 4),
        "best_thresh": round(best_th, 3),
    }


# ==============================================================================
# 4. TRAINING LOOP, STRUCTURAL RE-PARAMETERIZATION & ONNX EXPORT
# ==============================================================================

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    train_ds = FASTrainDataset(args.train_manifest, input_size=args.input_size, crop_scale=args.crop_scale)
    val_ds = FASValDataset(args.val_manifest, input_size=args.input_size, crop_scale=args.crop_scale)

    print(f"[Data] Train FAS samples: {len(train_ds)} | Val FAS samples: {len(val_ds)} | Device: {device}")

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(train_ds.sample_weights),
        num_samples=len(train_ds),
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Load pretrained RepGhostNet-0.5x backbone (RepGhostFAS)
    model = timm.create_model("repghostnet_050.in1k", pretrained=True, num_classes=2, drop_rate=0.2).to(device)

    # Label-smoothed CrossEntropy prevents overconfident spoof logits
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_acer = 999.0
    best_train_ckpt = os.path.join(args.out_dir, "repghostfas_best_unfused.pth")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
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
            f"BPCER={metrics['bpcer'] * 100:5.2f}% @ th={metrics['best_thresh']})"
        )

        if metrics["best_acer"] <= best_acer:
            best_acer = metrics["best_acer"]
            torch.save(model.state_dict(), best_train_ckpt)

    # --------------------------------------------------------------------------
    # STRUCTURAL RE-PARAMETERIZATION & EDGE EXPORT (.pth + .onnx)
    # --------------------------------------------------------------------------
    print(f"\n[Export] Loading best checkpoint (Val ACER={best_acer * 100:.2f}%)...")
    model.load_state_dict(torch.load(best_train_ckpt, map_location=device))
    model.eval()

    # Save un-fused checkpoint compatible with `benchmark_pipeline.py --repghostfas-ckpt`
    # (which calls `timm.utils.reparameterize_model()` automatically after loading!)
    pth_out = os.path.join(args.out_dir, "repghostfas_finetuned.pth")
    torch.save(model.state_dict(), pth_out)
    print(f"[Export] Saved PyTorch checkpoint -> {pth_out}")

    # Fuse RepGhost parallel BatchNorm branches for TensorRT FP16 on Jetson Nano
    deploy_model = timm.utils.reparameterize_model(model).to("cpu").eval()
    onnx_out = os.path.join(args.out_dir, "repghostfas_finetuned.onnx")
    dummy = torch.randn(1, 3, args.input_size, args.input_size)
    torch.onnx.export(
        deploy_model,
        dummy,
        onnx_out,
        input_names=["input"],
        output_names=["logits"],
        opset_version=14,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"[Export] Exported re-parameterized ONNX (Jetson Nano TensorRT ready) -> {onnx_out}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune RepGhostFAS on Local + CelebA-Spoof Manifests")
    parser.add_argument("--train-manifest", type=str, required=True, help="Path to 04_manifests/train_fas.json")
    parser.add_argument("--val-manifest", type=str, required=True, help="Path to 04_manifests/val_manifest.json")
    parser.add_argument("--out-dir", type=str, default="./weights/repghostfas", help="Output directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--input-size", type=int, default=112)
    parser.add_argument("--crop-scale", type=float, default=2.7)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()