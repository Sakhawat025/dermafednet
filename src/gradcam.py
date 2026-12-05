"""CBAM-guided Grad-CAM.

The target layer is the CBAM output (B, 1024, 8, 8). The backbone runs once under
no_grad; gradients are taken only through the dual-branch head, so Grad-CAM is
cheap (no backbone backward pass) and memory-safe on CPU.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .model import DermaFedNet


def compute_gradcam(
    model: DermaFedNet,
    x: torch.Tensor,
    class_idx: Optional[int] = None,
) -> Tuple[torch.Tensor, int, np.ndarray, bool]:
    """Return (logits[1, C], target_class, cam[H, W] in 0..1, used_fallback).

    Standard Grad-CAM applies ReLU to the weighted activation map. If that leaves an
    all-zero map (the class evidence is spread so that every cell is net-negative),
    the raw map is min-max normalised instead so the overlay is never blank.
    """
    model.eval()
    with torch.no_grad():
        feats = model.features(x)  # CBAM-refined feature map
    feats = feats.detach().requires_grad_(True)
    with torch.enable_grad():
        logits = model.classify(feats)
        target = int(logits.argmax(1).item()) if class_idx is None else int(class_idx)
        (grads,) = torch.autograd.grad(logits[0, target], feats)
    weights = grads.mean(dim=(2, 3), keepdim=True)  # GAP of gradients
    raw = (weights * feats.detach()).sum(dim=1, keepdim=True)  # (1,1,h,w)
    cam = F.relu(raw)
    fallback = bool(cam.max().item() <= 1e-12)
    if fallback:
        cam = raw
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].cpu().numpy()
    cam -= cam.min()
    peak = cam.max()
    cam = cam / peak if peak > 1e-12 else np.zeros_like(cam)
    return logits.detach(), target, cam.astype(np.float32), fallback


def _jet(v: np.ndarray) -> np.ndarray:
    """Matplotlib-free 'jet' colormap. v in [0,1] -> float RGB in [0,1]."""
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay_heatmap(rgb: np.ndarray, cam: np.ndarray, opacity: float = 0.45) -> np.ndarray:
    """Blend a jet heatmap over an RGB uint8 image (H, W, 3). Returns uint8."""
    opacity = float(np.clip(opacity, 0.0, 1.0))
    heat = _jet(np.clip(cam, 0.0, 1.0)) * 255.0
    out = (1.0 - opacity) * rgb.astype(np.float32) + opacity * heat
    return np.clip(out, 0, 255).astype(np.uint8)