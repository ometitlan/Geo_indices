"""DINOv3 models for E1 chip-level proportion learning."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor


VALID_FEATURE_MODES = {"simple", "enhanced"}
VALID_HEAD_TYPES = {"mlp", "residual"}


def load_processor(model_dir: Path):
    return AutoProcessor.from_pretrained(model_dir)


class E1DinoV3ProportionModel(nn.Module):
    """Predict a 4-class land-cover distribution from one NAIP chip."""

    def __init__(
        self,
        model_dir: Path,
        num_classes: int = 4,
        feature_mode: str = "enhanced",
        head_type: str = "mlp",
        hidden_dim: int = 256,
        residual_blocks: int = 2,
        dropout: float = 0.2,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        if feature_mode not in VALID_FEATURE_MODES:
            raise ValueError(f"feature_mode debe ser uno de {sorted(VALID_FEATURE_MODES)}")
        if head_type not in VALID_HEAD_TYPES:
            raise ValueError(f"head_type debe ser uno de {sorted(VALID_HEAD_TYPES)}")
        if residual_blocks < 1:
            raise ValueError("residual_blocks debe ser >= 1")

        self.model_dir = Path(model_dir)
        self.feature_mode = feature_mode
        self.head_type = head_type
        self.freeze_backbone = freeze_backbone
        self.backbone = AutoModel.from_pretrained(self.model_dir)

        hidden_size = int(getattr(self.backbone.config, "hidden_size"))
        feature_dim = hidden_size if feature_mode == "simple" else hidden_size * 4
        self.feature_dim = feature_dim

        self.head = build_proportion_head(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
            head_type=head_type,
            residual_blocks=residual_blocks,
        )

        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _spatial_tokens(self, outputs) -> Tuple[torch.Tensor, Tuple[int, int]]:
        hidden = outputs.last_hidden_state
        image_size = int(getattr(self.backbone.config, "image_size", 224))
        patch_size = int(getattr(self.backbone.config, "patch_size", 16))
        num_registers = int(getattr(self.backbone.config, "num_register_tokens", 0))
        grid = image_size // patch_size
        num_spatial = grid * grid
        start = 1 + num_registers
        spatial = hidden[:, start : start + num_spatial, :]
        if spatial.shape[1] != num_spatial:
            raise RuntimeError(f"Tokens espaciales inesperados: {spatial.shape}, esperado {num_spatial}")
        return spatial, (grid, grid)

    def extract_features(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                outputs = self.backbone(**inputs)
        else:
            outputs = self.backbone(**inputs)

        pooler = outputs.pooler_output
        if self.feature_mode == "simple":
            return pooler

        spatial, _ = self._spatial_tokens(outputs)
        spatial_mean = spatial.mean(dim=1)
        spatial_max = spatial.max(dim=1).values
        spatial_std = spatial.std(dim=1)
        return torch.cat([pooler, spatial_mean, spatial_max, spatial_std], dim=1)

    def extract_spatial_tokens(
        self,
        inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Return contextualized spatial tokens without global pooling."""
        if self.freeze_backbone:
            with torch.no_grad():
                outputs = self.backbone(**inputs)
        else:
            outputs = self.backbone(**inputs)
        return self._spatial_tokens(outputs)

    def forward(self, inputs: Dict[str, torch.Tensor], return_features: bool = False):
        features = self.extract_features(inputs)
        logits = self.head(features)
        probs = F.softmax(logits, dim=-1)
        output = {"logits": logits, "probs": probs}
        if return_features:
            output["features"] = features
        return output


class ResidualMLPBlock(nn.Module):
    """Residual feed-forward block for the chip-level proportion head."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ResidualProportionHead(nn.Module):
    """Deeper residual head for frozen ViT features."""

    def __init__(self, feature_dim: int, hidden_dim: int, num_classes: int, dropout: float, residual_blocks: int):
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[ResidualMLPBlock(hidden_dim, dropout) for _ in range(residual_blocks)])
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.input(features)
        x = self.blocks(x)
        return self.output(x)


def build_proportion_head(
    feature_dim: int,
    hidden_dim: int,
    num_classes: int,
    dropout: float,
    head_type: str,
    residual_blocks: int,
) -> nn.Module:
    if head_type == "mlp":
        return nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
    if head_type == "residual":
        return ResidualProportionHead(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
            residual_blocks=residual_blocks,
        )
    raise ValueError(f"head_type debe ser uno de {sorted(VALID_HEAD_TYPES)}")
