from __future__ import annotations

import logging

import torch
import torchvision.models as tv_models
from torch import nn

from src.cross_attention import CrossAttentionFeatureSelectionModule

try:
    import timm
except ImportError:
    timm = None

logger = logging.getLogger(__name__)


class LightweightSpatialBackbone(nn.Module):
    def __init__(self, out_channels: int = 768) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=4, padding=3),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 256, 3, stride=4, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Conv2d(256, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SwinCrossAttentionClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 200,
        num_queries: int = 4,
        embed_dim: int = 512,
        num_heads: int = 8,
        head_hidden_dim: int = 1024,
        dropout: float = 0.3,
        use_pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.backbone, feat_dim = self._build_backbone(use_pretrained)
        self.cross_attention_module = CrossAttentionFeatureSelectionModule(
            in_channels=feat_dim,
            embed_dim=embed_dim,
            num_queries=num_queries,
            num_heads=num_heads,
            dropout=min(dropout, 0.2),
        )
        fused_dim = embed_dim + (num_queries * embed_dim)
        self.classifier_head = nn.Sequential(
            nn.Linear(fused_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, num_classes),
        )

    @staticmethod
    def _build_backbone(use_pretrained: bool) -> tuple[nn.Module, int]:
        if use_pretrained and timm is not None:
            try:
                m = timm.create_model(
                    "swin_tiny_patch4_window7_224", pretrained=True, num_classes=0
                )
                return m, getattr(m, "num_features", 768)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Falling back from Swin pretrained weights: %s", exc)
        if use_pretrained:
            try:
                r = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT)
                return nn.Sequential(*list(r.children())[:-2]), 2048
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning(
                    "Falling back from ResNet-50 pretrained weights: %s", exc
                )
        return LightweightSpatialBackbone(768), 768

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        if isinstance(feat, (tuple, list)):
            feat = feat[-1]
        if feat.ndim == 2:
            feat = feat.unsqueeze(1)
        return self.classifier_head(self.cross_attention_module(feat))
