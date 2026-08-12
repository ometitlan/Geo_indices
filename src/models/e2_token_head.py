"""Shared token classifier with differentiable chip-level aggregation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


GLOBAL_FEATURE_BLOCKS = ("pooler", "mean", "max", "std")
GLOBAL_FEATURE_ALIASES = {
    "all": "all",
    "cls": "pooler",
    "pooler_output": "pooler",
    "spatial_mean": "mean",
    "spatial_max": "max",
    "spatial_std": "std",
    "stddev": "std",
    "stdev": "std",
}


def _split_global_feature_blocks(value) -> tuple[str, ...]:
    if isinstance(value, str):
        parts = [
            part.strip().lower()
            for part in value.replace("+", ",").split(",")
            if part.strip()
        ]
    else:
        parts = [str(part).strip().lower() for part in value if str(part).strip()]
    if not parts:
        raise ValueError("global_feature_blocks no puede estar vacio")
    return tuple(GLOBAL_FEATURE_ALIASES.get(part, part) for part in parts)


class E2TokenProportionModel(nn.Module):
    """Classify every contextualized token and average its class contribution."""

    def __init__(
        self,
        token_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        global_dim: int = 0,
        global_hidden_dim: int = 128,
        global_max_scale: float = 0.5,
        global_initial_scale: float = 0.1,
        global_fusion: str = "prior",
        global_feature_blocks: str | tuple[str, ...] = GLOBAL_FEATURE_BLOCKS,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.global_dim = int(global_dim)
        self.global_hidden_dim = int(global_hidden_dim)
        self.global_max_scale = float(global_max_scale)
        self.global_fusion = str(global_fusion)
        if self.global_fusion not in {"prior", "channel_gate"}:
            raise ValueError(
                "global_fusion debe ser 'prior' o 'channel_gate', "
                f"se obtuvo {self.global_fusion!r}"
            )
        self.head = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.num_classes),
        )
        if self.global_dim:
            if self.global_dim % self.token_dim != 0:
                raise ValueError(
                    "global_dim debe ser multiplo de token_dim para normalizar "
                    f"por bloques: {self.global_dim} % {self.token_dim}"
                )
            if not 0 < global_initial_scale < self.global_max_scale:
                raise ValueError(
                    "global_initial_scale debe estar entre 0 y global_max_scale"
                )
            self.global_block_count = self.global_dim // self.token_dim
            available_blocks = (
                GLOBAL_FEATURE_BLOCKS
                if self.global_block_count == len(GLOBAL_FEATURE_BLOCKS)
                else tuple(
                    f"block_{index}" for index in range(self.global_block_count)
                )
            )
            requested_blocks = _split_global_feature_blocks(global_feature_blocks)
            if requested_blocks == ("all",):
                requested_blocks = available_blocks
            duplicates = sorted(
                block
                for block in set(requested_blocks)
                if requested_blocks.count(block) > 1
            )
            if duplicates:
                raise ValueError(
                    f"Bloques globales duplicados: {duplicates}"
                )
            missing = sorted(set(requested_blocks) - set(available_blocks))
            if missing:
                raise ValueError(
                    "Bloques globales no disponibles: "
                    f"{missing}. Disponibles: {list(available_blocks)}"
                )
            self.global_feature_block_names = tuple(requested_blocks)
            self.global_feature_block_indices = tuple(
                available_blocks.index(block) for block in requested_blocks
            )
            self.selected_global_dim = (
                len(self.global_feature_block_indices) * self.token_dim
            )
            self.global_block_norm = nn.LayerNorm(self.token_dim)
            global_output_dim = (
                self.num_classes
                if self.global_fusion == "prior"
                else self.hidden_dim
            )
            self.global_head = nn.Sequential(
                nn.Linear(self.selected_global_dim, self.global_hidden_dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.global_hidden_dim, global_output_dim),
            )
            initial_ratio = global_initial_scale / (
                self.global_max_scale - global_initial_scale
            )
            self.global_scale_logit = nn.Parameter(
                torch.tensor(math.log(initial_ratio), dtype=torch.float32)
            )
        else:
            self.global_block_count = 0
            self.global_feature_block_names = tuple()
            self.global_feature_block_indices = tuple()
            self.selected_global_dim = 0
            self.global_block_norm = None
            self.global_head = None
            self.register_parameter("global_scale_logit", None)

    def global_scale(self) -> torch.Tensor:
        if self.global_scale_logit is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return self.global_max_scale * torch.sigmoid(self.global_scale_logit)

    def forward(
        self,
        tokens: torch.Tensor,
        global_features: torch.Tensor | None = None,
    ):
        if tokens.ndim != 3:
            raise ValueError(f"Se esperaban tokens [B,T,D], se obtuvo {tokens.shape}")
        token_hidden = self.head[3](self.head[2](self.head[1](self.head[0](tokens))))
        global_logits = None
        global_gate = None
        scale = self.global_scale()
        if self.global_head is not None:
            if global_features is None:
                raise ValueError("El modelo requiere global_features")
            if global_features.ndim != 2 or global_features.shape[1] != self.global_dim:
                raise ValueError(
                    "Features globales incompatibles: "
                    f"{global_features.shape}, esperado [B,{self.global_dim}]"
                )
            blocks = global_features.reshape(
                global_features.shape[0],
                self.global_block_count,
                self.token_dim,
            )
            blocks = blocks[:, self.global_feature_block_indices, :]
            normalized = self.global_block_norm(blocks).flatten(start_dim=1)
            global_context = self.global_head(normalized)
            if self.global_fusion == "prior":
                global_logits = global_context
                global_logits = global_logits - global_logits.mean(dim=-1, keepdim=True)
                token_logits = self.head[4](token_hidden)
                token_logits = token_logits + scale * global_logits[:, None, :]
            elif self.global_fusion == "channel_gate":
                global_gate = torch.tanh(global_context)
                token_hidden = token_hidden * (1.0 + scale * global_gate[:, None, :])
                token_logits = self.head[4](token_hidden)
            else:
                raise RuntimeError(f"Fusion global no soportada: {self.global_fusion}")
        elif global_features is not None:
            raise ValueError("El modelo token-only no acepta global_features")
        else:
            token_logits = self.head[4](token_hidden)
        token_probs = F.softmax(token_logits, dim=-1)
        chip_probs = token_probs.mean(dim=1)
        return {
            "token_logits": token_logits,
            "token_probs": token_probs,
            "chip_probs": chip_probs,
            "global_logits": global_logits,
            "global_gate": global_gate,
            "global_scale": scale,
        }
