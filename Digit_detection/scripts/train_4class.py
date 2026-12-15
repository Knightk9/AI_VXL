"""Train & evaluate the 4-class Air-Writing CNN ({0, 2, 4, 9}) on GPU/CPU.

Uses MNIST filtered to {0, 2, 4, 9} with air-writing / handwriting augmentations
(stroke thickness variation, affine transforms, and tracking-jitter simulation),
plus optional custom black-bg/white-ink PNGs under --custom-dir/{0,2,4,9}/.

Default output checkpoint: Digit_detection/models/digit_cnn.pth
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.digit_classifier import (  # noqa: E402
    CLASS_NAMES,
    DIGIT_TO_INDEX,
    AirDigitCNN,
)


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducible splits and training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_handwriting_augmentation(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate air-written / handwritten stroke variations on a 28x28 uint8 image."""
    out = img_u8.copy()

    # Vary stroke thickness (thin air-writing strokes vs thick MNIST strokes)
    morph = int(rng.integers(0, 4))
    if morph == 1:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8), iterations=1)
    elif morph == 2:
        out = cv2.erode(out, np.ones((2, 2), np.uint8), iterations=1)

    # Simulate slight tracking dropout (small gap in stroke)
    if rng.random() < 0.25:
        cx, cy = int(rng.integers(6, 22)), int(rng.integers(6, 22))
        r = int(rng.integers(1, 3))
        out[max(0, cy - r) : min(28, cy + r), max(0, cx - r) : min(28, cx + r)] = 0

    # Slight blur to mimic webcam/canvas anti-aliasing
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.6)

    return out


class Digit4ClassDataset(Dataset):
    """Dataset of 28x28 uint8 black-bg/white-ink images mapped to {0, 1, 2, 3}."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.images = images
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.RandomAffine(
                        degrees=18,
                        translate=(0.12, 0.12),
                        scale=(0.82, 1.15),
                        shear=10,
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,)),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,)),
                ]
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_u8 = self.images[idx]
        if self.augment:
            img_u8 = apply_handwriting_augmentation(img_u8, self.rng)
        pil_img = Image.fromarray(img_u8, mode="L")
        tensor = self.transform(pil_img)
        return tensor, int(self.labels[idx])


def filter_mnist_4class(mnist_ds: datasets.MNIST) -> tuple[np.ndarray, np.ndarray]:
    """Extract only target digits {0, 2, 4, 9} and remap labels to 0..3."""
    imgs = mnist_ds.data.numpy()
    raw_targets = mnist_ds.targets.numpy()

    mask = np.isin(raw_targets, list(DIGIT_TO_INDEX.keys()))
    filtered_imgs = imgs[mask].astype(np.uint8)
    filtered_labels = np.array([DIGIT_TO_INDEX[int(y)] for y in raw_targets[mask]], dtype=np.int64)
    return filtered_imgs, filtered_labels


def load_custom_handwriting(custom_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load optional black-bg/white-ink 28x28 PNGs from <custom_dir>/{0,2,4,9}/*.png."""
    images: list[np.ndarray] = []
    labels: list[int] = []
    for digit_str, label_idx in DIGIT_TO_INDEX.items():
        folder = custom_dir / str(digit_str)
        if not folder.is_dir():
            continue
        for img_path in sorted(folder.glob("*.png")):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (28, 28):
                img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
            images.append(img.astype(np.uint8))
            labels.append(label_idx)
    if not images:
        return np.empty((0, 28, 28), dtype=np.uint8), np.empty((0,), dtype=np.int64)
    return np.stack(images, axis=0), np.array(labels, dtype=np.int64)


def stratified_split(
    images: np.ndarray,
    labels: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into train/val preserving class proportions."""
    rng = np.random.default_rng(seed)
    train_idx: list[np.ndarray] = []
    val_idx: list[np.ndarray] = []

    for cls in range(len(CLASS_NAMES)):
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)
        n_val = max(1, int(round(len(cls_indices) * val_ratio)))
        val_idx.append(cls_indices[:n_val])
        train_idx.append(cls_indices[n_val:])

    tr = np.concatenate(train_idx)
    va = np.concatenate(val_idx)
    rng.shuffle(tr)
    rng.shuffle(va)
    return images[tr], labels[tr], images[va], labels[va]


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += batch_size

    return total_loss / max(1, total), correct / max(1, total)


@torch.inference_mode()
def evaluate_per_class(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Compute overall accuracy and per-class accuracy on the test set."""
    model.eval()
    class_correct = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    class_total = np.zeros(len(CLASS_NAMES), dtype=np.int64)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        preds = model(x).argmax(dim=1).cpu().numpy()
        targets = y.numpy()
        for idx in range(len(CLASS_NAMES)):
            mask = targets == idx
            class_total[idx] += int(mask.sum())
            class_correct[idx] += int((preds[mask] == idx).sum())

    overall = float(class_correct.sum() / max(1, class_total.sum()))
    per_class = {
        name: float(class_correct[i] / max(1, class_total[i]))
        for i, name in enumerate(CLASS_NAMES)
    }
    return overall, per_class


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 4-class AirDigitCNN ({0, 2, 4, 9}).")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument(
        "--custom-dir",
        type=Path,
        default=None,
        help="Optional folder with custom 28x28 black-bg/white-ink PNGs under {0,2,4,9}/",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=PROJECT_DIR / "models" / "digit_cnn.pth",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[INFO] Training on GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[INFO] CUDA not available, training on CPU")

    mnist_train_raw = datasets.MNIST(root=str(args.data_dir), train=True, download=True)
    mnist_test_raw = datasets.MNIST(root=str(args.data_dir), train=False, download=True)

    train_pool_imgs, train_pool_labels = filter_mnist_4class(mnist_train_raw)
    test_imgs, test_labels = filter_mnist_4class(mnist_test_raw)

    if args.custom_dir is not None and args.custom_dir.exists():
        c_imgs, c_labels = load_custom_handwriting(args.custom_dir)
        if len(c_labels) > 0:
            print(f"[INFO] Added {len(c_labels)} custom handwriting samples from {args.custom_dir}")
            train_pool_imgs = np.concatenate([train_pool_imgs, c_imgs], axis=0)
            train_pool_labels = np.concatenate([train_pool_labels, c_labels], axis=0)

    train_imgs, train_labels, val_imgs, val_labels = stratified_split(
        train_pool_imgs, train_pool_labels, val_ratio=args.val_ratio, seed=args.seed
    )
    print(
        f"[INFO] Dataset sizes -> Train: {len(train_labels)}, "
        f"Val: {len(val_labels)}, Test: {len(test_labels)}"
    )

    train_ds = Digit4ClassDataset(train_imgs, train_labels, augment=True, seed=args.seed)
    val_ds = Digit4ClassDataset(val_imgs, val_labels, augment=False, seed=args.seed)
    test_ds = Digit4ClassDataset(test_imgs, test_labels, augment=False, seed=args.seed)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin
    )

    model = AirDigitCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        is_best = (va_acc > best_val_acc) or (va_acc == best_val_acc and va_loss < best_val_loss)
        if is_best:
            best_val_acc = va_acc
            best_val_loss = va_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "digit_to_index": DIGIT_TO_INDEX,
                    "epoch": epoch,
                    "val_acc": va_acc,
                },
                args.out_path,
            )

        marker = " *" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f}{marker}"
        )

    best_ckpt = torch.load(args.out_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_acc, per_class_acc = evaluate_per_class(model, test_loader, device)

    print(f"\n[DONE] Best checkpoint saved to: {args.out_path}")
    print(f"[TEST] Overall Acc: {test_acc:.4f}")
    for cls_name, acc in per_class_acc.items():
        print(f"  - Class '{cls_name}': {acc:.4f}")


if __name__ == "__main__":
    main()
