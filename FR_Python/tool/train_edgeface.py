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
import inspect
import argparse
from collections import Counter, defaultdict
from typing import Dict, List, Any, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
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


def _apply_realistic_mask_112(rgb_112: np.ndarray) -> np.ndarray:
    """Applies a realistic 6-vertex shaded surgical/cloth mask over nose/mouth/chin on 112x112."""
    out = rgb_112.copy()
    h, w = out.shape[:2]
    palettes = [
        (72, 155, 215),   # surgical blue
        (38, 40, 46),     # black cloth
        (225, 228, 232),  # white KN95
        (138, 144, 152),  # gray cloth
    ]
    base_color = np.array(random.choice(palettes), dtype=np.float32)
    dx = random.randint(-3, 3)
    dy = random.randint(-4, 4)

    pts = np.array([
        [int(w * 0.50) + dx, int(h * 0.54) + dy],
        [int(w * 0.86) + dx, int(h * 0.60) + dy],
        [int(w * 0.82) + dx, int(h * 0.90) + dy],
        [int(w * 0.50) + dx, int(h * 0.99) + dy],
        [int(w * 0.18) + dx, int(h * 0.90) + dy],
        [int(w * 0.14) + dx, int(h * 0.60) + dy],
    ], dtype=np.int32)

    alpha = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(alpha, [pts], 1.0)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 1.0)

    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    shading = np.clip(1.05 - 0.25 * (xs ** 2), 0.75, 1.08)[:, :, None]
    mask_layer = np.clip(base_color[None, None, :] * shading, 0, 255)

    out = out.astype(np.float32) * (1.0 - alpha[:, :, None]) + mask_layer * alpha[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_edgeface_hardcase_aug(rgb_112: np.ndarray) -> np.ndarray:
    """
    Online augmentations targeting the 4 benchmark weaknesses:
      1. Head Pose & Landmark Jitter: Horizontal Flip + Mild Affine Jitter (+-6 deg, +-3px, 0.94..1.06)
      2. Backlight & Low-Light: Strong Gamma (0.40..2.20) + Contrast/Brightness + Glare Halo
      3. Face Mask: Realistic 6-vertex shaded surgical/cloth mask overlay (p=0.35)
      4. Motion / Compression: Occasional mild Gaussian blur
    """
    out = rgb_112.copy()

    # 1. Horizontal flip (symmetry for yawl / yawr)
    if random.random() < 0.5:
        out = cv2.flip(out, 1)

    # 2. Mild affine jitter for SCRFD landmark jitter tolerance
    if random.random() < 0.5:
        angle = random.uniform(-6.0, 6.0)
        scale = random.uniform(0.94, 1.06)
        tx = random.uniform(-3.0, 3.0)
        ty = random.uniform(-3.0, 3.0)
        M = cv2.getRotationMatrix2D((56.0, 56.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        out = cv2.warpAffine(out, M, (112, 112), borderMode=cv2.BORDER_REFLECT_101)

    # 3. Strong Gamma shift for low-light and backlight
    if random.random() < 0.75:
        gamma = random.uniform(0.40, 2.20)
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)

    if random.random() < 0.6:
        alpha = random.uniform(0.70, 1.35)
        beta = random.uniform(-28, 28)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 4. Mild directional backlight / glasses glare halo
    if random.random() < 0.25:
        gx = random.choice([random.uniform(8, 35), random.uniform(77, 104)])
        gy = random.uniform(25, 85)
        sigma = random.uniform(18.0, 34.0)
        yy, xx = np.mgrid[0:112, 0:112].astype(np.float32)
        halo = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma * sigma))
        strength = random.uniform(45.0, 115.0)
        out = np.clip(out.astype(np.float32) + halo[:, :, None] * strength, 0, 255).astype(np.uint8)

    # 5. Realistic Lower-Half Mask Overlay (forces EdgeFace to rely on eyes/forehead)
    if random.random() < 0.35:
        out = _apply_realistic_mask_112(out)

    # 6. Mild motion/defocus blur
    if random.random() < 0.15:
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
    def __init__(self, manifest_path: str, local_ratio: float = 0.30):
        self.base_dir = os.path.dirname(os.path.abspath(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.samples = data["samples"]
        unique_pids = sorted({s["person_id"] for s in self.samples})
        self.pid_to_idx = {pid: i for i, pid in enumerate(unique_pids)}
        self.num_classes = len(unique_pids)

        local_pids = sorted({s["person_id"] for s in self.samples if s.get("source") == "local"})
        pub_count = sum(1 for s in self.samples if s.get("source") != "local")
        local_pid_counts = Counter(s["person_id"] for s in self.samples if s.get("source") == "local")

        eff_local = local_ratio if (local_pids and pub_count > 0) else (1.0 if local_pids else 0.0)
        pub_ratio = 1.0 - eff_local

        self.sample_weights: List[float] = []
        for s in self.samples:
            if s.get("source") == "local":
                per_user = eff_local / max(1, len(local_pids))
                self.sample_weights.append(per_user / max(1, local_pid_counts[s["person_id"]]))
            else:
                self.sample_weights.append(pub_ratio / max(1, pub_count))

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
        for pid, ginfo in data.get("enrolled_gallery", {}).items():
            self.items.append({
                "file_path": ginfo["file_path"],
                "landmarks": ginfo["landmarks"],
                "person_id": pid,
                "is_gallery": True,
                "is_enrolled": True,
                "source": "local",
            })
        for sample in data.get("samples", []):
            src = sample.get("source", "unknown")
            for face in sample.get("faces", []):
                if face.get("is_real", True):
                    self.items.append({
                        "file_path": sample["file_path"],
                        "landmarks": face["landmarks"],
                        "person_id": face["person_id"],
                        "is_gallery": False,
                        "is_enrolled": bool(face.get("is_enrolled", False)),
                        "source": src,
                    })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, str, int, int]:
        it = self.items[idx]
        img_path = os.path.normpath(os.path.join(self.base_dir, it["file_path"]))
        img = cv2.imread(img_path)
        if img is None:
            aligned = np.zeros((112, 112, 3), dtype=np.uint8)
        else:
            aligned = align_face_5pts(img, it["landmarks"])
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).sub(0.5).div(0.5)
        return tensor, it["person_id"], it["source"], int(it["is_gallery"]), int(it["is_enrolled"])


# ==============================================================================
# 4. VALIDATION (1:1 EER + PUBLIC EER + OPEN-SET FNIR @ FPIR <= 1%)
# ==============================================================================

def _compute_eer_from_sims(gen_sims: List[float], imp_sims: List[float]) -> Tuple[float, float]:
    if not gen_sims or not imp_sims:
        return 0.0, 1.0
    gen_arr = np.asarray(gen_sims)
    imp_arr = np.asarray(imp_sims)
    best_diff, eer = 999.0, 1.0
    for th in np.linspace(0.05, 0.90, 171):
        far = float(np.mean(imp_arr >= th))
        frr = float(np.mean(gen_arr < th))
        if abs(far - frr) < best_diff:
            best_diff = abs(far - frr)
            eer = 0.5 * (far + frr)
    th_1pct = float(np.quantile(imp_arr, 0.99))
    tar_1pct = float(np.mean(gen_arr >= th_1pct))
    return eer, tar_1pct


@torch.inference_mode()
def evaluate_verification(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_embs, all_pids, all_srcs, all_gal, all_enr = [], [], [], [], []
    for x, pids, srcs, is_gals, is_enrs in loader:
        embs = F.normalize(model(x.to(device)), p=2, dim=1).cpu().numpy()
        all_embs.append(embs)
        all_pids.extend(list(pids))
        all_srcs.extend(list(srcs))
        all_gal.extend(is_gals.numpy().tolist())
        all_enr.extend(is_enrs.numpy().tolist())

    if not all_embs:
        return {"eer": 1.0, "pub_eer": 1.0, "local_fnir_1pct": 1.0, "tar_at_far_1pct": 0.0}

    embs_mat = np.vstack(all_embs)
    sim_mat = embs_mat @ embs_mat.T
    n = len(all_pids)

    # 1. Pairwise 1:1 EER (excluding gallery duplicates & fas_pub-vs-fas_pub synthetic IDs)
    gen_sims, imp_sims = [], []
    pub_gen, pub_imp = [], []
    for i in range(n):
        if all_gal[i]:
            continue
        for j in range(i + 1, n):
            if all_gal[j]:
                continue
            if all_srcs[i] == "fas_pub" and all_srcs[j] == "fas_pub":
                continue
            s = float(sim_mat[i, j])
            if all_pids[i] == all_pids[j]:
                gen_sims.append(s)
                if all_srcs[i] == "edgeface_pub" and all_srcs[j] == "edgeface_pub":
                    pub_gen.append(s)
            else:
                imp_sims.append(s)
                if all_srcs[i] == "edgeface_pub" and all_srcs[j] == "edgeface_pub":
                    pub_imp.append(s)

    eer, tar_1pct = _compute_eer_from_sims(gen_sims, imp_sims)
    pub_eer, _ = _compute_eer_from_sims(pub_gen, pub_imp)

    # 2. Open-Set FNIR @ FPIR <= 1% against enrolled_gallery
    gal_indices = {all_pids[i]: i for i in range(n) if all_gal[i]}
    local_fnir_1pct = 0.0
    if gal_indices:
        enr_recs = []
        imp_max_sims = []
        for i in range(n):
            if all_gal[i]:
                continue
            best_pid, best_s = max(((pid, float(sim_mat[i, gi])) for pid, gi in gal_indices.items()), key=lambda t: t[1])
            if all_enr[i]:
                enr_recs.append((all_pids[i], best_pid, best_s))
            else:
                imp_max_sims.append(best_s)
        if enr_recs and imp_max_sims:
            tau_1pct = float(np.quantile(imp_max_sims, 0.99))
            local_fnir_1pct = sum(
                1 for true_pid, pred_pid, s in enr_recs if (s < tau_1pct or pred_pid != true_pid)
            ) / len(enr_recs)

    return {
        "eer": round(eer, 4),
        "pub_eer": round(pub_eer, 4),
        "local_fnir_1pct": round(local_fnir_1pct, 4),
        "tar_at_far_1pct": round(tar_1pct, 4),
    }


# ==============================================================================
# 5. LAYER FREEZING, FINE-TUNING LOOP & ONNX EXPORT
# ==============================================================================

def freeze_early_layers(model: nn.Module, unfreeze_stage2: bool = False):
    """
    Freezes early convolutional stem and early EdgeNeXt stages so pretrained
    WebFace42M/Glint360K features are preserved; unlocks final stage (`stages.3`,
    optionally `stages.2`), final norm, and Low-Rank Linear (`head` / `LoRaLin`).
    """
    unlock_keys = ["stages.3", "head", "norm", "fc", "linear"]
    if unfreeze_stage2:
        unlock_keys.append("stages.2")

    total_params, trainable_params = 0, 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if any(k in name for k in unlock_keys):
            param.requires_grad = True
            trainable_params += param.numel()
        else:
            param.requires_grad = False
    print(f"[Freeze] Unlocked {trainable_params:,} / {total_params:,} params ({trainable_params / max(1, total_params) * 100:.1f}%) for safe fine-tuning.")


def train(args):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    train_ds = EdgeFaceTrainDataset(args.train_manifest, local_ratio=args.local_ratio)
    val_ds = EdgeFaceValDataset(args.val_manifest)
    n_epoch_samples = args.samples_per_epoch if args.samples_per_epoch > 0 else len(train_ds)
    print(f"[Data] Train faces: {len(train_ds)} ({train_ds.num_classes} IDs, samples/epoch={n_epoch_samples}, local_ratio={args.local_ratio}) | Val items: {len(val_ds)} | Device: {device}")

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(train_ds.sample_weights),
        num_samples=n_epoch_samples,
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2, pin_memory=(device.type == "cuda"), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    # Load official pretrained EdgeFace-XS (gamma=0.6, 1.77M params)
    backbone = torch.hub.load(
        "otroshi/edgeface", args.variant, source="github", pretrained=True, trust_repo=True
    ).to(device)

    if not args.unfreeze_all:
        freeze_early_layers(backbone, unfreeze_stage2=args.unfreeze_stage2)

    cosface_head = CosFaceHead(embedding_dim=512, num_classes=train_ds.num_classes, s=32.0, m=0.35).to(device)
    criterion = nn.CrossEntropyLoss()

    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": cosface_head.parameters(), "lr": args.lr * 5.0},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    init_metrics = evaluate_verification(backbone, val_loader, device)
    init_pub_eer = init_metrics["pub_eer"]
    best_obj = 0.5 * init_metrics["eer"] + 0.5 * init_metrics["local_fnir_1pct"]
    print(
        f"[Baseline] Before Fine-Tune -> Val EER: {init_metrics['eer'] * 100:.2f}% | "
        f"Pub EER: {init_pub_eer * 100:.2f}% | Local FNIR@1%: {init_metrics['local_fnir_1pct'] * 100:.2f}% | "
        f"TAR@1%: {init_metrics['tar_at_far_1pct'] * 100:.2f}%"
    )

    best_pth = os.path.join(args.out_dir, "edgeface_finetuned.pth")
    torch.save(backbone.state_dict(), best_pth)

    for epoch in range(1, args.epochs + 1):
        backbone.train()
        cosface_head.train()
        running_loss, total = 0.0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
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
        obj = 0.5 * val_m["eer"] + 0.5 * val_m["local_fnir_1pct"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} | CosFace Loss: {running_loss / max(1, total):.4f} | "
            f"Val EER: {val_m['eer'] * 100:5.2f}% | Pub EER: {val_m['pub_eer'] * 100:5.2f}% | "
            f"Local FNIR@1%: {val_m['local_fnir_1pct'] * 100:5.2f}% | TAR@1%: {val_m['tar_at_far_1pct'] * 100:5.2f}%"
        )

        if val_m["pub_eer"] <= init_pub_eer + 0.015 and obj <= best_obj:
            best_obj = obj
            torch.save(backbone.state_dict(), best_pth)

    # --------------------------------------------------------------------------
    # EXPORT FINE-TUNED BACKBONE TO ONNX (JETSON NANO + BENCHMARK_PIPELINE READY)
    # --------------------------------------------------------------------------
    print(f"\n[Export] Loading best EdgeFace weights (best obj={best_obj * 100:.2f}%)...")
    backbone.load_state_dict(torch.load(best_pth, map_location="cpu"))
    backbone = backbone.to("cpu").eval()

    onnx_out = os.path.join(args.out_dir, "edgeface_finetuned.onnx")
    data_sidecar = onnx_out + ".data"
    if os.path.exists(data_sidecar):
        os.remove(data_sidecar)

    dummy = torch.randn(1, 3, 112, 112)
    export_sig = inspect.signature(torch.onnx.export).parameters
    export_kwargs: Dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["embedding"],
        "opset_version": 14,
        "dynamic_axes": {"input": {0: "batch"}, "embedding": {0: "batch"}},
    }
    if "dynamo" in export_sig:
        export_kwargs["dynamo"] = False
    if "external_data" in export_sig:
        export_kwargs["external_data"] = False
    torch.onnx.export(backbone, dummy, onnx_out, **export_kwargs)
    onnx_model = onnx.load(onnx_out)
    onnx.checker.check_model(onnx_model)
    assert not os.path.exists(data_sidecar), f"Unexpected external sidecar created: {data_sidecar}"

    with torch.inference_mode():
        pt_emb = backbone(dummy).numpy()
    ort_sess = ort.InferenceSession(onnx_out, providers=["CPUExecutionProvider"])
    ort_emb = ort_sess.run(["embedding"], {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_emb - ort_emb)))
    assert max_diff < 5e-4, f"ONNX parity check failed: max_diff={max_diff}"
    print(f"[Export] Exported single-file EdgeFace ONNX ({os.path.getsize(onnx_out) / 1024:.1f} KB, max_diff={max_diff:.2e}) -> {onnx_out}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune EdgeFace with CosFace Loss & Hard-Case Augmentations")
    parser.add_argument("--train-manifest", type=str, required=True, help="Path to 04_manifests/train_edgeface.json")
    parser.add_argument("--val-manifest", type=str, required=True, help="Path to 04_manifests/val_manifest.json")
    parser.add_argument("--out-dir", type=str, default="./weights/edgeface", help="Output directory")
    parser.add_argument("--variant", type=str, default="edgeface_xs_gamma_06", help="EdgeFace variant")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--local-ratio", type=float, default=0.30, help="Sampling ratio for local p01/p02 subjects")
    parser.add_argument("--samples-per-epoch", type=int, default=1600, help="Weighted samples drawn per epoch")
    parser.add_argument("--unfreeze-stage2", action="store_true", help="Also unfreeze stages.2 alongside stages.3")
    parser.add_argument("--unfreeze-all", action="store_true", help="Unfreeze all layers (default freezes early stages)")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()