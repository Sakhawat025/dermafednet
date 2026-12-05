"""Preprocessing, single-view inference and report generation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import numpy as np
import torch
from PIL import Image, ImageOps

from .gradcam import compute_gradcam
from .model import CLASS_FULL_NAMES, CLASS_NAMES

IMG_SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DISCLAIMER = (
    "Research / educational demo only. This is NOT a medical device and does not "
    "provide a medical diagnosis. Consult a qualified dermatologist for any skin concern."
)


@dataclass
class Prediction:
    rgb: np.ndarray  # (256, 256, 3) uint8 model input view
    cam: np.ndarray  # (256, 256) float32 in 0..1
    probs: List[float]  # softmax over CLASS_NAMES
    pred_idx: int
    target_idx: int  # class used for Grad-CAM
    cam_fallback: bool = False  # True if ReLU map was empty and raw map was used

    @property
    def pred_name(self) -> str:
        return CLASS_NAMES[self.pred_idx]

    @property
    def pred_full_name(self) -> str:
        return CLASS_FULL_NAMES[self.pred_name]

    @property
    def confidence(self) -> float:
        return float(self.probs[self.pred_idx])

    @property
    def target_name(self) -> str:
        return CLASS_NAMES[self.target_idx]


def load_rgb_256(image: Image.Image) -> np.ndarray:
    """EXIF-fix, RGB convert, resize to 256x256 -> uint8 array."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """uint8 HWC -> normalized float CHW batch of 1 (ImageNet stats)."""
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).contiguous()


def run_inference(model, image: Image.Image, target_idx: Optional[int] = None) -> Prediction:
    """Single-view forward pass + CBAM Grad-CAM. target_idx=None -> predicted class."""
    rgb = load_rgb_256(image)
    x = to_tensor(rgb)
    device = next(model.parameters()).device
    logits, target, cam, fallback = compute_gradcam(model, x.to(device), target_idx)
    probs = torch.softmax(logits.float(), dim=1)[0].cpu().tolist()
    return Prediction(
        rgb=rgb,
        cam=cam,
        probs=probs,
        pred_idx=int(np.argmax(probs)),
        target_idx=target,
        cam_fallback=fallback,
    )


def sorted_probabilities(probs: List[float]):
    """[(name, full_name, prob)] sorted high -> low."""
    rows = [(CLASS_NAMES[i], CLASS_FULL_NAMES[CLASS_NAMES[i]], float(p)) for i, p in enumerate(probs)]
    return sorted(rows, key=lambda r: r[2], reverse=True)


def build_report(pred: Prediction, source_name: str, weights_name: str, opacity: float) -> str:
    lines = [
        "DermaFedNet - Skin Lesion Analysis Summary",
        "=" * 44,
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Image     : {source_name}",
        f"Weights   : {weights_name}",
        f"Input     : RGB, {IMG_SIZE}x{IMG_SIZE}, ImageNet normalization, single view",
        "",
        f"Predicted class : {pred.pred_name} ({pred.pred_full_name})",
        f"Confidence      : {pred.confidence * 100:.2f}%",
        f"Grad-CAM target : {pred.target_name} ({CLASS_FULL_NAMES[pred.target_name]}), overlay opacity {opacity:.2f}",
        "",
        "Class probabilities (sorted):",
    ]
    for name, full, p in sorted_probabilities(pred.probs):
        lines.append(f"  {name:<5} {full:<26} {p * 100:6.2f}%")
    lines += ["", "DISCLAIMER", DISCLAIMER, ""]
    return "\n".join(lines)