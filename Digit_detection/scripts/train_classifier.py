"""Train & evaluate the 5-class Open-Set Air-Writing CNN ({0, 2, 4, 9} + REJECT).

Splits data into Train / Validation / Test, selects the best checkpoint on Val,
logs per-epoch metrics, and evaluates the held-out Test set with full metrics.

Outputs (under --out-dir, default models/):
  - digit_cnn.pth         Best model checkpoint (< 5 MB)
  - training_log.csv      Per-epoch Train & Val metrics
  - training_curves.png   Loss, Target Acc, and FP/FAR curves
  - confusion_matrix.png  Test Confusion Matrix (Raw vs Dual-Gate)
  - test_metrics.json     Full Test report (Accuracy, Balanced Acc, Precision,
                          Recall, Specificity, NPV, F1, MCC, FAR/FP)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, matthews_corrcoef
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.digit_classifier import (  # noqa: E402
    CLASS_NAMES,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DIGIT_TO_INDEX,
    REJECT_INDEX,
    AirDigitCNN,
    apply_dual_gate,
)

FOLDER_TO_LABEL: dict[str, int] = {
    "0": 0,
    "2": 1,
    "4": 2,
    "9": 3,
    "reject": REJECT_INDEX,
}


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducible splits, training, and evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_air_writing_noise(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic air-writing thickness, dropout, and edge-speckle perturbations."""
    out = img_u8.copy()

    morph_choice = int(rng.integers(0, 4))
    if morph_choice == 1:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8), iterations=1)
    elif morph_choice == 2:
        out = cv2.erode(out, np.ones((2, 2), np.uint8), iterations=1)

    if rng.random() < 0.30:
        cx, cy = int(rng.integers(6, 22)), int(rng.integers(6, 22))
        r = int(rng.integers(1, 3))
        out[max(0, cy - r) : min(28, cy + r), max(0, cx - r) : min(28, cx + r)] = 0

    if rng.random() < 0.25:
        ex, ey = int(rng.integers(1, 27)), int(rng.integers(1, 27))
        if ex < 5 or ex > 22 or ey < 5 or ey > 22:
            out[ey, ex] = int(rng.integers(140, 256))

    return out


def generate_synthetic_noise_sample(rng: np.random.Generator) -> np.ndarray:
    """Generate a 28x28 uint8 black-bg/white-ink non-digit noise drawing for REJECT."""
    canvas = np.zeros((28, 28), dtype=np.uint8)
    pattern = int(rng.integers(0, 5))
    thickness = int(rng.integers(1, 3))

    if pattern == 0:
        p1 = (int(rng.integers(2, 26)), int(rng.integers(2, 26)))
        p2 = (int(rng.integers(2, 26)), int(rng.integers(2, 26)))
        cv2.line(canvas, p1, p2, 255, thickness=thickness)
    elif pattern == 1:
        num_pts = int(rng.integers(4, 9))
        pts = rng.integers(3, 25, size=(num_pts, 2))
        for i in range(num_pts - 1):
            cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]), 255, thickness=thickness)
    elif pattern == 2:
        cx, cy = int(rng.integers(10, 18)), int(rng.integers(10, 18))
        prev = None
        for step in range(20):
            angle = step * 0.45
            rad = 1.5 + step * 0.45
            px = int(np.clip(cx + rad * np.cos(angle), 2, 25))
            py = int(np.clip(cy + rad * np.sin(angle), 2, 25))
            if prev is not None:
                cv2.line(canvas, prev, (px, py), 255, thickness=1)
            prev = (px, py)
    elif pattern == 3:
        for _ in range(int(rng.integers(3, 18))):
            x, y = int(rng.integers(2, 26)), int(rng.integers(2, 26))
            cv2.circle(canvas, (x, y), int(rng.integers(0, 2)), int(rng.integers(150, 256)), -1)
    else:
        p1 = (int(rng.integers(0, 12)), int(rng.integers(0, 12)))
        p2 = (int(rng.integers(14, 28)), int(rng.integers(0, 14)))
        cv2.line(canvas, p1, p2, 255, thickness=thickness)

    if rng.random() < 0.6:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.6)
    return canvas


def build_mnist_pool(
    data_dir: Path,
    train: bool,
    num_synthetic_noise: int,
    max_reject_mnist: Optional[int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load MNIST split, remap to 5 classes, and append synthetic REJECT noise."""
    base = datasets.MNIST(root=str(data_dir), train=train, download=True)
    rng = np.random.default_rng(seed)

    images_list: list[np.ndarray] = []
    labels_list: list[int] = []
    reject_pool: list[np.ndarray] = []

    for img, digit in zip(base.data.numpy(), base.targets.numpy()):
        d = int(digit)
        if d in DIGIT_TO_INDEX:
            images_list.append(img)
            labels_list.append(DIGIT_TO_INDEX[d])
        else:
            reject_pool.append(img)

    if max_reject_mnist is not None and len(reject_pool) > max_reject_mnist:
        chosen = rng.choice(len(reject_pool), size=max_reject_mnist, replace=False)
        reject_pool = [reject_pool[int(i)] for i in chosen]

    images_list.extend(reject_pool)
    labels_list.extend([REJECT_INDEX] * len(reject_pool))

    if num_synthetic_noise > 0:
        noise_imgs = [generate_synthetic_noise_sample(rng) for _ in range(num_synthetic_noise)]
        images_list.extend(noise_imgs)
        labels_list.extend([REJECT_INDEX] * num_synthetic_noise)

    return np.stack(images_list, axis=0), np.array(labels_list, dtype=np.int64)


def load_png_folder(root_dir: Path, repeat: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Load real 28x28 lossless PNG samples from subfolders 0/, 2/, 4/, 9/, reject/."""
    imgs: list[np.ndarray] = []
    labels: list[int] = []
    for folder_name, label in FOLDER_TO_LABEL.items():
        sub_dir = root_dir / folder_name
        if not sub_dir.is_dir():
            continue
        for png_path in sorted(sub_dir.glob("*.png")):
            img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (28, 28):
                img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
            imgs.append(img)
            labels.append(label)

    if not imgs:
        raise ValueError(f"No valid PNG files found under {root_dir} in {list(FOLDER_TO_LABEL)}")

    stacked = np.stack(imgs * max(1, repeat), axis=0)
    targets = np.array(labels * max(1, repeat), dtype=np.int64)
    return stacked, targets


class ArrayDigitDataset(Dataset):
    """In-memory (N, 28, 28) uint8 dataset with optional air-writing augmentation."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool, seed: int = 42) -> None:
        self.images = images  # (N, 28, 28) uint8
        self.labels = labels  # (N,) int64
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.spatial_tf = (
            transforms.RandomAffine(
                degrees=20,
                translate=(0.10, 0.10),
                scale=(0.82, 1.15),
                shear=12,
                fill=0,
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_u8 = self.images[idx]
        if self.augment and self.spatial_tf is not None:
            pil_img = self.spatial_tf(Image.fromarray(img_u8, mode="L"))
            img_u8 = apply_air_writing_noise(np.array(pil_img, dtype=np.uint8), self.rng)

        arr = (img_u8.astype(np.float32) / 255.0 - 0.5) / 0.5
        return torch.from_numpy(arr).unsqueeze(0), int(self.labels[idx])


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (avg_loss, raw_accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * y.size(0)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.size(0))

    return total_loss / max(1, total), correct / max(1, total)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute confusion matrix and full per-class + overall evaluation metrics."""
    labels_idx = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    total_samples = int(cm.sum())

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for idx, name in enumerate(CLASS_NAMES):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total_samples - tp - fp - fn)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[name] = {
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 6),
            "recall_sensitivity": round(recall, 6),
            "specificity": round(specificity, 6),
            "npv": round(npv, 6),
            "f1_score": round(f1, 6),
        }

    target_mask = y_true != REJECT_INDEX
    reject_mask = y_true == REJECT_INDEX
    target_acc = float((y_pred[target_mask] == y_true[target_mask]).mean())
    far = float((y_pred[reject_mask] != REJECT_INDEX).mean())

    return {
        "overall_accuracy": round(float((y_pred == y_true).mean()), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "target_accuracy": round(target_acc, 6),
        "far_fp_rate": round(far, 6),
        "macro_precision": round(float(np.mean(precisions)), 6),
        "macro_recall": round(float(np.mean(recalls)), 6),
        "macro_f1": round(float(np.mean(f1s)), 6),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "per_class": per_class,
        "cm": cm,
    }


@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    conf_threshold: float,
    margin_threshold: float,
) -> dict[str, object]:
    """Evaluate loss, raw metrics, and dual-gated metrics on a dataset split."""
    model.eval()
    total_loss = 0.0
    total = 0
    all_targets: list[int] = []
    all_raw_preds: list[int] = []
    all_gated_preds: list[int] = []

    for x, y in loader:
        x_dev, y_dev = x.to(device), y.to(device)
        logits = model(x_dev)
        loss = criterion(logits, y_dev)
        total_loss += float(loss.item()) * y.size(0)
        total += int(y.size(0))

        probs_batch = F.softmax(logits, dim=1).cpu().numpy()
        for probs, target in zip(probs_batch, y.numpy()):
            gated = apply_dual_gate(probs, conf_threshold, margin_threshold)
            gated_idx = REJECT_INDEX if gated.digit is None else CLASS_NAMES.index(gated.digit)
            all_targets.append(int(target))
            all_raw_preds.append(int(np.argmax(probs)))
            all_gated_preds.append(gated_idx)

    y_true = np.array(all_targets)
    return {
        "loss": total_loss / max(1, total),
        "raw": compute_classification_metrics(y_true, np.array(all_raw_preds)),
        "gated": compute_classification_metrics(y_true, np.array(all_gated_preds)),
    }


def save_training_log_csv(history: list[dict[str, float | int]], csv_path: Path) -> None:
    """Save per-epoch training & validation metrics to a CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_training_curves(history: list[dict[str, float | int]], fig_path: Path) -> None:
    """Plot Train/Val Loss, Accuracy, and Val FP/FAR curves across epochs."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(r["epoch"]) for r in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], marker="s", label="Val Loss")
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [r["train_acc"] * 100 for r in history], marker="o", label="Train Acc")
    axes[1].plot(epochs, [r["val_raw_acc"] * 100 for r in history], marker="^", label="Val Overall Acc (Raw)")
    axes[1].plot(epochs, [r["val_gated_target_acc"] * 100 for r in history], marker="s", label="Val Target Acc (Gated)")
    axes[1].set_title("Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, [r["val_raw_far"] * 100 for r in history], marker="^", label="Val FP/FAR (Raw)")
    axes[2].plot(epochs, [r["val_gated_far"] * 100 for r in history], marker="s", color="crimson", label="Val FP/FAR (Dual Gate)")
    axes[2].axhline(5.0, color="gray", linestyle="--", linewidth=1.0, label="Max Allowed FAR (5%)")
    axes[2].set_title("False Acceptance Rate / FP (%)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("FAR (%)")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    fig.suptitle("Training & Validation History", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def _draw_cm_panel(ax: plt.Axes, cm: np.ndarray, title: str) -> None:
    """Render one confusion matrix heatmap with counts and row-normalized percentages."""
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(np.float32) / row_sums

    ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=10.5, pad=10)
    ticks = np.arange(len(CLASS_NAMES))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            if i == REJECT_INDEX and j != REJECT_INDEX and cm[i, j] > 0:
                color = "darkred" if cm_norm[i, j] <= 0.55 else "yellow"
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=8.5)


def save_confusion_matrix_plot(test_eval: dict[str, object], save_path: Path) -> None:
    """Save side-by-side Test Confusion Matrix figure (Raw vs Dual Gate)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    raw = test_eval["raw"]
    gated = test_eval["gated"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    _draw_cm_panel(
        axes[0],
        raw["cm"],
        (
            f"Test Set — Raw Argmax\n"
            f"Target Acc: {raw['target_accuracy'] * 100:.2f}% | FP (FAR): {raw['far_fp_rate'] * 100:.2f}% | "
            f"MCC: {raw['mcc']:.4f}"
        ),
    )
    _draw_cm_panel(
        axes[1],
        gated["cm"],
        (
            f"Test Set — With Dual Gate (Anti-FP)\n"
            f"Target Acc: {gated['target_accuracy'] * 100:.2f}% | FP (FAR): {gated['far_fp_rate'] * 100:.2f}% | "
            f"MCC: {gated['mcc']:.4f}"
        ),
    )

    fig.suptitle("Held-Out Test Confusion Matrix ({0, 2, 4, 9} + REJECT)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def print_detailed_report(label: str, metrics: dict[str, object]) -> None:
    """Print overall and per-class metrics table to console."""
    print(f"\n--- {label} ---")
    print(
        f"Overall Acc: {metrics['overall_accuracy'] * 100:.2f}% | "
        f"Balanced Acc: {metrics['balanced_accuracy'] * 100:.2f}% | "
        f"Target Acc: {metrics['target_accuracy'] * 100:.2f}% | "
        f"FP (FAR): {metrics['far_fp_rate'] * 100:.2f}%"
    )
    print(
        f"Macro Precision: {metrics['macro_precision'] * 100:.2f}% | "
        f"Macro Recall: {metrics['macro_recall'] * 100:.2f}% | "
        f"Macro F1: {metrics['macro_f1'] * 100:.2f}% | "
        f"MCC: {metrics['mcc']:.4f}"
    )
    print(f"{'Class':<8} {'Supp':>6} {'Prec':>8} {'Recall':>8} {'Spec':>8} {'NPV':>8} {'F1':>8} {'FP':>6} {'FN':>6}")
    per_class = metrics["per_class"]
    for name in CLASS_NAMES:
        c = per_class[name]
        print(
            f"{name:<8} {c['support']:>6d} "
            f"{c['precision'] * 100:>7.2f}% {c['recall_sensitivity'] * 100:>7.2f}% "
            f"{c['specificity'] * 100:>7.2f}% {c['npv'] * 100:>7.2f}% "
            f"{c['f1_score'] * 100:>7.2f}% {c['fp']:>6d} {c['fn']:>6d}"
        )


def save_metrics_json(
    test_eval: dict[str, object],
    split_counts: dict[str, int],
    best_epoch: int,
    model_size_mb: float,
    json_path: Path,
) -> None:
    """Export JSON report without raw numpy arrays."""
    def _strip_cm(block: dict[str, object]) -> dict[str, object]:
        out = {k: v for k, v in block.items() if k != "cm"}
        out["confusion_matrix"] = block["cm"].tolist()
        return out

    payload = {
        "class_names": list(CLASS_NAMES),
        "best_epoch_on_val": best_epoch,
        "model_size_mb": round(model_size_mb, 3),
        "split_counts": split_counts,
        "test_loss": round(float(test_eval["loss"]), 6),
        "test_raw": _strip_cm(test_eval["raw"]),
        "test_dual_gate": _strip_cm(test_eval["gated"]),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 5-class {0, 2, 4, 9, REJECT} Air-Writing CNN")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data" / "mnist")
    parser.add_argument("--extra-data-dir", type=Path, default=None, help="Optional PNG folder (0/,2/,4/,9/,reject/)")
    parser.add_argument("--resume", type=Path, default=None, help="Optional .pth checkpoint to fine-tune")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "models")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONF_THRESHOLD)
    parser.add_argument("--margin-threshold", type=float, default=DEFAULT_MARGIN_THRESHOLD)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    pool_imgs, pool_labels = build_mnist_pool(
        args.data_dir, train=True, num_synthetic_noise=4000, max_reject_mnist=12000, seed=args.seed
    )
    train_imgs, val_imgs, train_labels, val_labels = train_test_split(
        pool_imgs, pool_labels, test_size=args.val_ratio, stratify=pool_labels, random_state=args.seed
    )

    if args.extra_data_dir is not None:
        extra_imgs, extra_labels = load_png_folder(args.extra_data_dir, repeat=5)
        print(f"[INFO] Added {len(extra_labels)} extra PNG samples (after 5x repeat) to Train split")
        train_imgs = np.concatenate([train_imgs, extra_imgs], axis=0)
        train_labels = np.concatenate([train_labels, extra_labels], axis=0)

    test_imgs, test_labels = build_mnist_pool(
        args.data_dir, train=False, num_synthetic_noise=1500, max_reject_mnist=None, seed=args.seed + 40
    )

    split_counts = {"train": len(train_labels), "val": len(val_labels), "test": len(test_labels)}
    print(f"[INFO] Splits -> Train: {split_counts['train']} | Val: {split_counts['val']} | Test: {split_counts['test']}")

    train_loader = DataLoader(
        ArrayDigitDataset(train_imgs, train_labels, augment=True, seed=args.seed + 1),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ArrayDigitDataset(val_imgs, val_labels, augment=False, seed=args.seed + 2),
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        ArrayDigitDataset(test_imgs, test_labels, augment=False, seed=args.seed + 3),
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    model = AirDigitCNN(num_classes=len(CLASS_NAMES)).to(device)
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        print(f"[INFO] Resumed weights from {args.resume}")

    class_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.2], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_model = args.out_dir / "digit_cnn.pth"
    history: list[dict[str, float | int]] = []
    best_score = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        val_eval = evaluate_split(model, val_loader, criterion, device, args.conf_threshold, args.margin_threshold)
        val_raw = val_eval["raw"]
        val_gated = val_eval["gated"]

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(float(val_eval["loss"]), 6),
            "val_raw_acc": round(float(val_raw["overall_accuracy"]), 6),
            "val_raw_far": round(float(val_raw["far_fp_rate"]), 6),
            "val_gated_target_acc": round(float(val_gated["target_accuracy"]), 6),
            "val_gated_far": round(float(val_gated["far_fp_rate"]), 6),
            "val_gated_mcc": round(float(val_gated["mcc"]), 6),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_eval['loss']:.4f} TargetAcc: {val_gated['target_accuracy'] * 100:.2f}% "
            f"FP(FAR): {val_gated['far_fp_rate'] * 100:.2f}% MCC: {val_gated['mcc']:.4f}"
        )

        score = float(val_gated["target_accuracy"]) - 1.5 * float(val_gated["far_fp_rate"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "conf_threshold": args.conf_threshold,
                    "margin_threshold": args.margin_threshold,
                    "best_epoch": best_epoch,
                },
                out_model,
            )

    # Load best Val checkpoint for final independent Test evaluation
    best_ckpt = torch.load(out_model, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_eval = evaluate_split(model, test_loader, criterion, device, args.conf_threshold, args.margin_threshold)

    out_csv = args.out_dir / "training_log.csv"
    out_curves = args.out_dir / "training_curves.png"
    out_cm = args.out_dir / "confusion_matrix.png"
    out_json = args.out_dir / "test_metrics.json"

    save_training_log_csv(history, out_csv)
    save_training_curves(history, out_curves)
    save_confusion_matrix_plot(test_eval, out_cm)
    model_size_mb = out_model.stat().st_size / (1024 * 1024)
    save_metrics_json(test_eval, split_counts, best_epoch, model_size_mb, out_json)

    print(f"\n=== FINAL HELD-OUT TEST REPORT (Best Val Checkpoint: Epoch {best_epoch}) ===")
    print_detailed_report("Test Set — Raw Argmax", test_eval["raw"])
    print_detailed_report("Test Set — With Dual Gate (Anti-FP)", test_eval["gated"])

    print("\n=== SAVED ARTIFACTS ===")
    print(f"Model checkpoint: {out_model} ({model_size_mb:.2f} MB)")
    print(f"Training log CSV: {out_csv}")
    print(f"Training curves:  {out_curves}")
    print(f"Confusion matrix: {out_cm}")
    print(f"Metrics JSON:     {out_json}")


if __name__ == "__main__":
    main()
