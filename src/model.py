"""DermaFedNet architecture, aligned to final_model.pt (raw state_dict, 420 keys).

Checkpoint layout (verified):
    pos                      (1, 64, 384)   learnable positional embedding (8x8 grid)
    backbone.0.{0,1}.*       ConvNeXt V2-Base stem (4x4 conv s4 + LayerNorm2d)
    backbone.1.{0..3}.*      stages, depths (3, 3, 27, 3), dims (128, 256, 512, 1024)
    norm.*                   LayerNorm2d(1024) applied to backbone feature map
    cbam.mlp.{0,2}.*         channel attention (1x1 convs 1024 -> 64 -> 1024)
    cbam.spatial.*           spatial attention (7x7 conv, 2 -> 1)
    gem.p                    GeM pooling exponent (1,)
    proj.*                   1x1 conv 1024 -> 384
    transformer.layers.0/1   2 x TransformerEncoderLayer(d=384, ff=768)
    tok_norm.*               LayerNorm(384)
    head.0 / head.2 / head.5 LayerNorm(1408) / Linear(1408,512) / Linear(512,8)

Pure PyTorch (no timm needed). Parameter names are identical to the checkpoint.
Items the weights cannot reveal (nhead, activations, norm_first) live in ModelConfig.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES: List[str] = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
CLASS_FULL_NAMES: Dict[str, str] = {
    "AK": "Actinic Keratosis",
    "BCC": "Basal Cell Carcinoma",
    "BKL": "Benign Keratosis",
    "DF": "Dermatofibroma",
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevus",
    "SCC": "Squamous Cell Carcinoma",
    "VASC": "Vascular Lesion",
}


@dataclass
class ModelConfig:
    """Choices that are NOT recoverable from the state_dict (shapes are identical)."""

    num_classes: int = 8
    nhead: int = int(os.environ.get("DERMA_NHEAD", 6))  # 384 = 6 x 64
    tf_activation: str = os.environ.get("DERMA_TF_ACT", "gelu")  # gelu | relu
    tf_norm_first: bool = os.environ.get("DERMA_TF_NORM_FIRST", "1") == "1"
    head_activation: str = os.environ.get("DERMA_HEAD_ACT", "gelu")  # gelu | relu | silu
    dropout: float = 0.0  # inference only


# ----------------------------------------------------------------------------
# ConvNeXt V2 building blocks (match timm parameter names)
# ----------------------------------------------------------------------------
class LayerNorm2d(nn.LayerNorm):
    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__(c, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class GRN(nn.Module):
    """Global Response Normalization (channels-last input)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, H, W, C)
        gx = x.norm(p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return x + torch.addcmul(self.bias, self.weight, x * nx)


class GRNMlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.grn = GRN(hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.grn(self.act(self.fc1(x))))


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = GRNMlp(dim, 4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.conv_dw(x).permute(0, 2, 3, 1)
        x = self.mlp(self.norm(x)).permute(0, 3, 1, 2)
        return x + shortcut


class Downsample(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(LayerNorm2d(cin), nn.Conv2d(cin, cout, 2, stride=2))


class Stage(nn.Module):
    def __init__(self, cin: int, cout: int, depth: int, downsample: bool):
        super().__init__()
        self.downsample = Downsample(cin, cout) if downsample else nn.Identity()
        self.blocks = nn.Sequential(*[ConvNeXtV2Block(cout) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.downsample(x))


def build_convnextv2_base_backbone() -> nn.Sequential:
    dims, depths = (128, 256, 512, 1024), (3, 3, 27, 3)
    stem = nn.Sequential(nn.Conv2d(3, dims[0], 4, stride=4), LayerNorm2d(dims[0]))
    stages = nn.Sequential(
        *[
            Stage(dims[max(i - 1, 0)], dims[i], depths[i], downsample=i > 0)
            for i in range(4)
        ]
    )
    return nn.Sequential(stem, stages)  # -> keys backbone.0.* and backbone.1.*


# ----------------------------------------------------------------------------
# CBAM, GeM
# ----------------------------------------------------------------------------
class CBAM(nn.Module):
    def __init__(self, channels: int = 1024, reduction: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels // reduction, channels, 1),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        x = x * torch.sigmoid(avg + mx)
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(s))


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(self.p), 1).pow(1.0 / self.p).flatten(1)


_ACTS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}


# ----------------------------------------------------------------------------
# DermaFedNet
# ----------------------------------------------------------------------------
class DermaFedNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg
        self.backbone = build_convnextv2_base_backbone()
        self.norm = LayerNorm2d(1024)
        self.cbam = CBAM(1024, 16)
        self.gem = GeM()
        self.proj = nn.Conv2d(1024, 384, 1)
        self.pos = nn.Parameter(torch.zeros(1, 64, 384))
        layer = nn.TransformerEncoderLayer(
            d_model=384,
            nhead=cfg.nhead,
            dim_feedforward=768,
            dropout=cfg.dropout,
            activation=cfg.tf_activation,
            batch_first=True,
            norm_first=cfg.tf_norm_first,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.tok_norm = nn.LayerNorm(384)
        self.head = nn.Sequential(
            nn.LayerNorm(1408),  # head.0
            nn.Dropout(cfg.dropout),  # head.1
            nn.Linear(1408, 512),  # head.2
            _ACTS[cfg.head_activation](),  # head.3
            nn.Dropout(cfg.dropout),  # head.4
            nn.Linear(512, cfg.num_classes),  # head.5
        )

    # -- split forward so Grad-CAM can differentiate w.r.t. the CBAM output ----
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone -> norm -> CBAM. Returns (B, 1024, H/32, W/32)."""
        return self.cbam(self.norm(self.backbone(x)))

    def classify(self, feat: torch.Tensor) -> torch.Tensor:
        """Dual branch (GeM + Spatial Transformer) on CBAM features -> logits."""
        g = self.gem(feat)  # (B, 1024)
        t = self.proj(feat).flatten(2).transpose(1, 2)  # (B, N, 384)
        if t.shape[1] != self.pos.shape[1]:  # non-256 input: resample pos grid
            side = int(t.shape[1] ** 0.5)
            ps = int(self.pos.shape[1] ** 0.5)
            pos = self.pos.reshape(1, ps, ps, 384).permute(0, 3, 1, 2)
            pos = F.interpolate(pos, size=(side, side), mode="bilinear", align_corners=False)
            pos = pos.flatten(2).transpose(1, 2)
        else:
            pos = self.pos
        t = self.tok_norm(self.transformer(t + pos)).mean(1)  # (B, 384)
        return self.head(torch.cat([g, t], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify(self.features(x))


# ----------------------------------------------------------------------------
# Checkpoint loading
# ----------------------------------------------------------------------------
_WRAPPER_KEYS = ("state_dict", "model_state_dict", "model", "net")


def _extract_state_dict(obj) -> Tuple[Dict[str, torch.Tensor], str]:
    if isinstance(obj, nn.Module):
        return obj.state_dict(), "nn.Module"
    if isinstance(obj, dict):
        for k in _WRAPPER_KEYS:
            v = obj.get(k)
            if isinstance(v, nn.Module):
                return v.state_dict(), k
            if isinstance(v, dict) and v:
                return v, k
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj, "raw state_dict"
    raise ValueError("Unrecognised checkpoint format (no state_dict found).")


def _clean_keys(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    for prefix in ("module.", "model."):
        if sd and all(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items()}
    return sd


def load_model(weights_path: str, device: str = "cpu", cfg: ModelConfig | None = None):
    """Build DermaFedNet and load weights. Returns (model, report dict)."""
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    notes: List[str] = []
    try:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception as e:  # checkpoint holds non-tensor objects
        notes.append(f"weights_only load failed ({type(e).__name__}); retried with full unpickling.")
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd, source = _extract_state_dict(ckpt)
    sd = _clean_keys(dict(sd))

    model = DermaFedNet(cfg)
    own = model.state_dict()
    shape_bad = [
        (k, tuple(v.shape), tuple(own[k].shape))
        for k, v in sd.items()
        if k in own and tuple(v.shape) != tuple(own[k].shape)
    ]
    for k, _, _ in shape_bad:
        sd.pop(k)
    result = model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    report = {
        "source": source,
        "num_checkpoint_keys": len(sd) + len(shape_bad),
        "num_model_keys": len(own),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "shape_mismatches": shape_bad,
        "notes": notes,
        "ok": not (result.missing_keys or result.unexpected_keys or shape_bad),
    }
    del ckpt, sd  # free the temporary copy of the weights (~365 MB)
    return model, report