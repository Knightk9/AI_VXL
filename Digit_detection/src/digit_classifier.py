"""Lightweight Open-Set PyTorch CNN for {0, 2, 4, 9} + REJECT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES: tuple[str, ...] = ("0", "2", "4", "9", "REJECT")
TARGET_DIGITS: tuple[str, ...] = ("0", "2", "4", "9")
REJECT_INDEX: int = 4
DIGIT_TO_INDEX: dict[int, int] = {0: 0, 2: 1, 4: 2, 9: 3}

DEFAULT_CONF_THRESHOLD: float = 0.85
DEFAULT_MARGIN_THRESHOLD: float = 0.25


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference output after applying the Post-CNN dual gate."""

    digit: Optional[str]
    raw_label: str
    confidence: float
    margin: float
    probabilities: tuple[float, ...]


class AirDigitCNN(nn.Module):
    """Compact PyTorch CNN (< 5 MB) for 28x28 grayscale air-written digits.

    Input tensor shape: (B, 1, 28, 28), float32 normalized to [-1.0, 1.0].
    Output logits shape: (B, 5) corresponding to CLASS_NAMES.
    """

    def __init__(self, num_classes: int = len(CLASS_NAMES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # (B, 32, 14, 14)
            nn.Dropout2d(0.15),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # (B, 64, 7, 7)
            nn.Dropout2d(0.20),
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),  # (B, 96, 3, 3)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(96 * 3 * 3, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for input tensor x of shape (B, 1, 28, 28)."""
        x = self.features(x)
        return self.classifier(x)


def apply_dual_gate(
    probs: np.ndarray,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> PredictionResult:
    """Apply open-set dual gate to suppress False Positives.

    Emits a target digit only if top1 != REJECT, top1_prob >= conf_threshold,
    and (top1_prob - top2_prob) >= margin_threshold.
    """
    sorted_idx = np.argsort(probs)[::-1]
    top1_idx = int(sorted_idx[0])
    top2_idx = int(sorted_idx[1])
    top1_prob = float(probs[top1_idx])
    margin = float(probs[top1_idx] - probs[top2_idx])
    raw_label = CLASS_NAMES[top1_idx]

    accepted = (
        top1_idx != REJECT_INDEX
        and top1_prob >= conf_threshold
        and margin >= margin_threshold
    )
    return PredictionResult(
        digit=raw_label if accepted else None,
        raw_label=raw_label,
        confidence=top1_prob,
        margin=margin,
        probabilities=tuple(float(p) for p in probs),
    )


class DigitClassifier:
    """Runtime wrapper loading a trained checkpoint for real-time inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
        device: Optional[str] = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.margin_threshold = margin_threshold
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = AirDigitCNN(num_classes=len(CLASS_NAMES)).to(self.device)
        ckpt = torch.load(Path(checkpoint_path), map_location=self.device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @staticmethod
    def image_to_tensor(gray_28x28: np.ndarray) -> torch.Tensor:
        """Convert uint8 (28, 28) black-bg/white-ink image to float32 (1, 1, 28, 28) in [-1, 1]."""
        if gray_28x28.shape != (28, 28):
            raise ValueError(f"Expected (28, 28) grayscale image, got {gray_28x28.shape}")
        arr = gray_28x28.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

    @torch.inference_mode()
    def predict_tensor(self, tensor: torch.Tensor) -> PredictionResult:
        """Predict digit from normalized float32 tensor of shape (1, 1, 28, 28)."""
        logits = self.model(tensor.to(self.device))
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        return apply_dual_gate(probs, self.conf_threshold, self.margin_threshold)

    def predict_image(self, gray_28x28: np.ndarray) -> PredictionResult:
        """Predict digit directly from a uint8 (28, 28) grayscale image."""
        return self.predict_tensor(self.image_to_tensor(gray_28x28))
