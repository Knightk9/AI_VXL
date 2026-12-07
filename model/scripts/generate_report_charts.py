"""Generate presentation-ready charts for dataset distribution and CNN pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from scripts.train_classifier import build_mnist_pool  # noqa: E402
from src.digit_classifier import CLASS_NAMES, REJECT_INDEX  # noqa: E402


def generate_dataset_chart(out_path: Path, seed: int = 42, val_ratio: float = 0.15) -> dict[str, list[int]]:
    """Plot exact sample counts per class across Train/Val/Test plus 28x28 sample tiles."""
    data_dir = PROJECT_DIR / "data" / "mnist"
    pool_imgs, pool_labels = build_mnist_pool(
        data_dir, train=True, num_synthetic_noise=4000, max_reject_mnist=12000, seed=seed
    )
    train_imgs, val_imgs, train_labels, val_labels = train_test_split(
        pool_imgs, pool_labels, test_size=val_ratio, stratify=pool_labels, random_state=seed
    )
    test_imgs, test_labels = build_mnist_pool(
        data_dir, train=False, num_synthetic_noise=1500, max_reject_mnist=None, seed=seed + 40
    )

    counts = {
        "Train": [int((train_labels == i).sum()) for i in range(len(CLASS_NAMES))],
        "Val": [int((val_labels == i).sum()) for i in range(len(CLASS_NAMES))],
        "Test": [int((test_labels == i).sum()) for i in range(len(CLASS_NAMES))],
    }

    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.38)

    # Top: Grouped bar chart of class counts
    ax_bar = fig.add_subplot(gs[0])
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    colors = ["#2563eb", "#16a34a", "#ea580c"]

    for idx, (split_name, color) in enumerate(zip(("Train", "Val", "Test"), colors)):
        vals = counts[split_name]
        bars = ax_bar.bar(
            x + (idx - 1) * width,
            vals,
            width=width,
            label=f"{split_name} (n={sum(vals):,})",
            color=color,
            alpha=0.90,
        )
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 220,
                f"{h:,}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(
        [
            'Class "0"',
            'Class "2"',
            'Class "4"',
            'Class "9"',
            'Class "REJECT"\n(MNIST {1,3,5,6,7,8} + Synthetic Noise)',
        ],
        fontsize=10,
    )
    ax_bar.set_ylabel("Number of 28x28 Samples", fontsize=10.5)
    ax_bar.set_ylim(0, max(counts["Train"]) * 1.18)
    ax_bar.set_title(
        "Dataset Distribution Across 5 Classes (MNIST + Synthetic Noise, No Data Leakage)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend(loc="upper left", frameon=True)

    # Bottom: 28x28 sample preview grid (3 examples per class, separating MNIST reject & synthetic noise)
    gs_samples = gs[1].subgridspec(2, 6, wspace=0.18, hspace=0.25)
    sample_groups = [
        ('Class "0"', pool_imgs[pool_labels == 0][:2]),
        ('Class "2"', pool_imgs[pool_labels == 1][:2]),
        ('Class "4"', pool_imgs[pool_labels == 2][:2]),
        ('Class "9"', pool_imgs[pool_labels == 3][:2]),
        ("REJECT\n(Other MNIST)", pool_imgs[pool_labels == REJECT_INDEX][:2]),
        ("REJECT\n(Synthetic Noise)", pool_imgs[-2:]),
    ]

    for col, (title, imgs) in enumerate(sample_groups):
        for row in range(2):
            ax_img = fig.add_subplot(gs_samples[row, col])
            ax_img.imshow(imgs[row], cmap="gray", vmin=0, vmax=255)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            if row == 0:
                ax_img.set_title(title, fontsize=9.5, fontweight="bold", pad=4)

    fig.text(
        0.5,
        0.015,
        "Input format for all samples: uint8 (28, 28) black background (0) / white ink (255) -> normalized tensor (1, 1, 28, 28) in [-1, 1]",
        ha="center",
        fontsize=9.5,
        style="italic",
        color="#374151",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return counts


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#111827")
    ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=8.5, color="#374151")


def generate_pipeline_diagram(out_path: Path) -> None:
    """Render clean architecture & tensor-shape diagram for AirDigitCNN -> DigitClassifier."""
    fig, ax = plt.subplots(figsize=(15, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.93,
        "AirDigitCNN & Key 'R' (DigitClassifier) Data Flow",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#111827",
    )

    stages = [
        (0.02, 0.42, 0.13, 0.36, "Input Image", "28x28 Gray\nTensor (1,1,28,28)", "#eff6ff", "#2563eb"),
        (0.18, 0.42, 0.14, 0.36, "Conv Block 1\n+ MaxPool", "32 ch, 3x3\n-> (1,32,14,14)", "#f0fdf4", "#16a34a"),
        (0.35, 0.42, 0.14, 0.36, "Conv Block 2\n+ MaxPool", "64 ch, 3x3\n-> (1,64,7,7)", "#f0fdf4", "#16a34a"),
        (0.52, 0.42, 0.14, 0.36, "Conv Block 3\n+ AvgPool", "96 ch, 3x3\n-> (1,96,3,3)", "#f0fdf4", "#16a34a"),
        (0.69, 0.42, 0.13, 0.36, "Flatten + FC\n(AirDigitCNN)", "864 -> 128 -> 5\nLogits (1, 5)", "#fef3c7", "#d97706"),
        (0.85, 0.42, 0.13, 0.36, "Key 'R' Output\n(Dual Gate)", 'digit: "0,2,4,9"\nor None + conf', "#fdf2f8", "#db2777"),
    ]

    for i, st in enumerate(stages):
        _draw_box(ax, *st)
        if i < len(stages) - 1:
            x_start = st[0] + st[2] + 0.005
            x_end = stages[i + 1][0] - 0.005
            y_mid = st[1] + st[3] / 2
            ax.annotate(
                "",
                xy=(x_end, y_mid),
                xytext=(x_start, y_mid),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", lw=2.0, color="#4b5563"),
            )

    # Bottom detail bar explaining the 5 logits -> Dual Gate -> Key R output
    detail_box = patches.FancyBboxPatch(
        (0.02, 0.07),
        0.96,
        0.24,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#f9fafb",
        edgecolor="#9ca3af",
        linewidth=1.2,
    )
    ax.add_patch(detail_box)
    ax.text(
        0.50,
        0.23,
        '5 Logits (1, 5) map strictly to CLASS_NAMES = ("0", "2", "4", "9", "REJECT")  -- e.g. [-2.1, -1.5, 6.4, 0.3, -3.0] -> Softmax -> 99.7% "4"',
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1f2937",
    )
    ax.text(
        0.50,
        0.13,
        "Dual Gate (Anti-FP): Accepts digit ONLY if top1 != REJECT, confidence >= 0.85, and (top1 - top2) >= 0.25; otherwise emits None.",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#b91c1c",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = PROJECT_DIR / "models"
    counts = generate_dataset_chart(out_dir / "dataset_distribution.png")
    generate_pipeline_diagram(out_dir / "cnn_pipeline_diagram.png")
    print("Dataset counts:", counts)
    print("Saved:", out_dir / "dataset_distribution.png")
    print("Saved:", out_dir / "cnn_pipeline_diagram.png")


if __name__ == "__main__":
    main()
