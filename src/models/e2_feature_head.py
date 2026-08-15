"""Proportion head trained on cached frozen DINOv3 features."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dinov3 import build_proportion_head


class E2CachedFeatureProportionModel(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        residual_blocks: int = 2,
        dropout: float = 0.2,
        head_type: str = "residual",
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.head_type = head_type
        self.head = build_proportion_head(
            feature_dim=self.feature_dim,
            hidden_dim=int(hidden_dim),
            num_classes=self.num_classes,
            dropout=float(dropout),
            head_type=head_type,
            residual_blocks=int(residual_blocks),
        )

    def forward(self, features: torch.Tensor):
        logits = self.head(features)
        return {"logits": logits, "probs": F.softmax(logits, dim=-1)}
