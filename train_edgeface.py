#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Google Colab Fine-Tuning Script for EdgeFace (`edgeface_xs_gamma_06`)
=====================================================================
Fine-tunes ONLY the upper transformer stage & Low-Rank Linear (`LoRaLin`) layers
of EdgeFace (freezing early stem/stages to prevent catastrophic forgetting) using
CosFace / ArcFace Margin Loss + targeted Hard-Case Online Augmentations:
  - Random Gamma / Brightness / Contrast (fixes `low` light & `backlight`)
  - Random Horizontal Flip (improves `yawl` / `yawr` symmetry)
  - Random Lower-Half Mask Cutout (improves `mask` robustness)

Evaluates 1:1 Verification EER & TAR@FAR=1% on `val_manifest.json` every epoch
and exports `edgeface_finetuned.onnx` (112x112 -> 512-D, ready for `benchmark_pipeline.py`
and Jetson Nano TensorRT FP16).

Install on Google Colab:
    !pip install -q timm onnx onnxruntime-gpu opencv-python-headless

Usage on Google Colab:
    !python train_edgeface.py \
      --train-manifest ./dataset_root/04_manifests/train_edgeface.json \
      --val-manifest   ./dataset_root/04_manifests/val_manifest.json \
      --out-dir        ./weights/edgeface \
      --epochs 15 --batch-size 32 --lr 1e-4
"""

import os
import json
import math
import random
import argparse
from typing import Dict, List, Any, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# Standard 112x112 5-point Umeyama template (identical to inference & benchmark)
ARCFACE_DST_5PTS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


# ==============================================================================
# 1. 5-POINT ALIGNMENT & TARGETED HARD-CASE AUGMENTATIONS
# ==============================================================================

def align_face_5pts(frame_bgr: np.ndarray, landmarks_5pts: List[List[float]]) -> np.ndarray:
    src = np.asarray(landmarks_5pts, dtype=np.float32).reshape(5, 2)
    M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST_5PTS, method=cv2.LMEDS)
    if M is None:
        M = cv2.getAffineTransform(src[:3], ARCFACE_DST_5PTS[:3])
    return cv2.warpAffine(frame_bgr, M, (112, 112), borderValue=0.0)


def apply_edgeface_hardcase_aug(rgb_112: np.ndarray) -> np.ndarray:
    """
    Online augmentations targeting the 4 benchmark weaknesses:
      1. Backlight & Low-Light: Random Gamma (0.45..2.0) + Contrast/Brightness
      2. Head Pose Symmetry: Random Horizontal Flip
      3. Face Mask: Random Lower-Half Cutout (p=0.25) covering mouth/nose
      4. Motion / Compression: Occasional mild Gaussian blur
    """
    out = rgb_112.copy()

    # 1. Horizontal flip (symmetry for yawl / yawr)
    if random.random() < 0.5:
        out = cv2.flip(out, 1)

    # 2. Strong Gamma shift for low-light and backlight
    if random.random() < 0.7:
        gamma = random.uniform(0.45, 2.0)
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)

    if random.random() < 0.5:
        alpha = random.uniform(0.75, 1.30)
        beta = random.uniform(-25, 25)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 3. Synthetic Lower-Half Mask Cutout (forces EdgeFace to rely on eyes/forehead)
    if random.random() < 0.25:
        y_start = random.randint(58, 70)
        mask_col = random.choice([(68, 150, 210), (35, 38, 44), (220, 224, 228)])
        out[y_start:112, 10:102] = mask_col

    # 4. Mild motion/defocus blur
    if random.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), 0)

    return out


# ==============================================================================
# 2. COSFACE MARGIN HEAD (STABLE FOR SMALL/MEDIUM FINE-TUNING)
# ==============================================================================

class CosFaceHead(nn.Module):
    """
    CosFace (Large Margin Cosine Loss): s * (cos(theta) - m) for the ground-truth class.
    More numerically stable than ArcFace when fine-tuning on 100-500 identities.
    """

    def __init__(self, embedding_dim: int, num_classes: int, s: float = 32.0, m: float = 0.35):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb_norm = F.normalize(embeddings, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(emb_norm, w_norm)  # (B, C)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = self.s * (cosine - one_hot * self.m)
        return logits


# ==============================================================================
# 3. PYTORCH DATASETS (TRAIN + VAL VERIFICATION)
# ==============================================================================

class EdgeFaceTrainDataset(Dataset):
    def __init__(self, manifest_path: str):
        self.base_dir = os.path.dirname(os.path.abspath(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.samples = data["samples"]
        unique_pids = sorted({s["person_id"] for s in self.samples})
        self.pid_to_idx = {pid: i for i, pid in enumerate(unique_pids)}
        self.num_classes = len(unique_pids)
        self.sample_weights = [float(s.get("sample_weight", 1.0)) for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        s = self.samples[idx]
        img_path = os.path.normpath(os.path.join(self.base_dir, s["file_path"]))
        img = cv2.imread(img_path)
        if img is None:
            aligned = np.zeros((112, 112, 3), dtype=np.uint8)
        else:
            aligned = align_face_5pts(img, s["landmarks"])

        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        rgb = apply_edgeface_hardcase_aug(rgb)

        # Normalize to [-1, 1] exactly as expected by EdgeFace
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).sub(0.5).div(0.5)
        label = self.pid_to_idx[s["person_id"]]
        return tensor, label


class EdgeFaceValDataset(Dataset):
    def __init__(self, val_manifest_path: str):
        self.base_dir = os.path.dirname(os.path.abspath(val_manifest_path))
        with open(val_manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.items: List[Dict[str, Any]] = []
        # Include gallery images + real probe faces for 1:1 pairwise verification
        for pid, ginfo in data.get("enrolled_gallery", {}).items():
            self.items.append({"file_path": ginfo["file_path"], "landmarks": ginfo["landmarks"], "person_id": pid})
        for sample in data.get("samples", []):
            for face in sample.get("faces", []):
                if face.get("is_real", True):
                    self.items.append({
                        "file_path": sample["file_path"],
                        "landmarks": face["landmarks"],
                        "person_id": face["person_id"],
                    })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        it = self.items[idx]
        img_path = os.path.normpath(os.path.join(self.base_dir, it["file_path"]))
        img = cv2.imread(img_path)
        if img is None:
            aligned = np.zeros((112, 112, 3), dtype=np.uint8)
        else:
            aligned = align_face_5pts(img, it["landmarks"])
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).sub(0.5).div(0.5)
        return tensor, it["person_id"]


# ==============================================================================
# 4. VALIDATION (1:1 PAIRWISE VERIFICATION EER & TAR@FAR=1%)
# ==============================================================================

@torch.inference_mode()
def evaluate_verification(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_embs, all_pids = [], []
    for x, pids in loader:
        embs = F.normalize(model(x.to(device)), p=2, dim=1).cpu().numpy()
        all_embs.append(embs)
        all_pids.extend(list(pids))

    if not all_embs:
        return {"eer": 1.0, "tar_at_far_1pct": 0.0}

    embs_mat = np.vstack(all_embs)
    sim_mat = embs_mat @ embs_mat.T
    n = len(all_pids)
    gen_sims, imp_sims = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if all_pids[i] == all_pids[j]:
                gen_sims.append(float(sim_mat[i, j]))
            else:
                imp_sims.append(float(sim_mat[i, j]))

    if not gen_sims or not imp_sims:
        return {"eer": 0.0, "tar_at_far_1pct": 1.0}

    gen_arr = np.asarray(gen_sims)
    imp_arr = np.asarray(imp_sims)
    best_diff, eer = 999.0, 1.0
    for th in np.linspace(0.10, 0.90, 161):
        far = float(np.mean(imp_arr >= th))
        frr = float(np.mean(gen_arr < th))
        if abs(far - frr) < best_diff:
            best_diff = abs(far - frr)
            eer = 0.5 * (far + frr)

    th_1pct = float(np.quantile(imp_arr, 0.99))
    tar_1pct = float(np.mean(gen_arr >= th_1pct))
    return {"eer": round(eer, 4), "tar_at_far_1pct": round(tar_1pct, 4)}


# ==============================================================================
# 5. LAYER FREEZING, FINE-TUNING LOOP & ONNX EXPORT
# ==============================================================================

def freeze_early_layers(model: nn.Module):
    """
    Freezes early convolutional stem and first 2 EdgeNeXt stages so pretrained
    WebFace42M/Glint360K features are preserved; unlocks only the final stage
    (stages.3), final norm, and Low-Rank Linear (`head` / `LoRaLin`) layers.
    """
    total_params, trainable_params = 0, 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if any(k in name for k in ("stages.3", "head", "norm", "fc", "linear")):
            param.requires_grad = True
            trainable_params += param.numel()
        else:
            param.requires_grad = False
    print(f"[Freeze] Unlocked {trainable_params:,} / {total_params:,} params ({trainable_params / max(1, total_params) * 100:.1f}%) for safe fine-tuning.")


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    train_ds = EdgeFaceTrainDataset(args.train_manifest)
    val_ds = EdgeFaceValDataset(args.val_manifest)
    print(f"[Data] Train faces: {len(train_ds)} ({train_ds.num_classes} IDs) | Val faces: {len(val_ds)} | Device: {device}")

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(train_ds.sample_weights),
        num_samples=len(train_ds),
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Load official pretrained EdgeFace-XS (gamma=0.6, 1.77M params)
    backbone = torch.hub.load(
        "otroshi/edgeface", args.variant, source="github", pretrained=True, trust_repo=True
    ).to(device)

    if not args.unfreeze_all:
        freeze_early_layers(backbone)

    cosface_head = CosFaceHead(embedding_dim=512, num_classes=train_ds.num_classes, s=32.0, m=0.35).to(device)
    criterion = nn.CrossEntropyLoss()

    # Differential LR: small LR for pretrained backbone, 5x higher LR for new CosFace classification head
    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": cosface_head.parameters(), "lr": args.lr * 5.0},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # Baseline verification before fine-tuning
    init_metrics = evaluate_verification(backbone, val_loader, device)
    print(f"[Baseline] Before Fine-Tune -> Val EER: {init_metrics['eer'] * 100:.2f}% | TAR@FAR=1%: {init_metrics['tar_at_far_1pct'] * 100:.2f}%")

    best_eer = init_metrics["eer"]
    best_pth = os.path.join(args.out_dir, "edgeface_finetuned.pth")
    torch.save(backbone.state_dict(), best_pth)

    for epoch in range(1, args.epochs + 1):
        backbone.train()
        cosface_head.train()
        running_loss, total = 0.0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                embs = backbone(x)
                logits = cosface_head(embs, y)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * x.size(0)
            total += x.size(0)

        scheduler.step()
        val_m = evaluate_verification(backbone, val_loader, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | CosFace Loss: {running_loss / max(1, total):.4f} | "
            f"Val EER: {val_m['eer'] * 100:5.2f}% | TAR@FAR=1%: {val_m['tar_at_far_1pct'] * 100:5.2f}%"
        )

        if val_m["eer"] <= best_eer:
            best_eer = val_m["eer"]
            torch.save(backbone.state_dict(), best_pth)

    # --------------------------------------------------------------------------
    # EXPORT FINE-TUNED BACKBONE TO ONNX (JETSON NANO + BENCHMARK_PIPELINE READY)
    # --------------------------------------------------------------------------
    print(f"\n[Export] Loading best EdgeFace weights (Val EER={best_eer * 100:.2f}%)...")
    backbone.load_state_dict(torch.load(best_pth, map_location="cpu"))
    backbone = backbone.to("cpu").eval()

    onnx_out = os.path.join(args.out_dir, "edgeface_finetuned.onnx")
    dummy = torch.randn(1, 3, 112, 112)
    torch.onnx.export(
        backbone,
        dummy,
        onnx_out,
        input_names=["input"],
        output_names=["embedding"],
        opset_version=14,
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
    )
    print(f"[Export] Exported EdgeFace ONNX -> {onnx_out}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune EdgeFace with CosFace Loss & Hard-Case Augmentations")
    parser.add_argument("--train-manifest", type=str, required=True, help="Path to 04_manifests/train_edgeface.json")
    parser.add_argument("--val-manifest", type=str, required=True, help="Path to 04_manifests/val_manifest.json")
    parser.add_argument("--out-dir", type=str, default="./weights/edgeface", help="Output directory")
    parser.add_argument("--variant", type=str, default="edgeface_xs_gamma_06", help="EdgeFace variant")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--unfreeze-all", action="store_true", help="Unfreeze all layers (default freezes early stages)")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()