"""Split attention pooling head for frozen DINOv3 E2 tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPool(nn.Module):
    """Learn one weighted summary over a token set."""

    def __init__(self, token_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(token_dim)
        self.score = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3:
            raise ValueError(f"Se esperaban tokens [B,T,D], se obtuvo {tokens.shape}")
        normalized = self.norm(tokens)
        logits = self.score(normalized).squeeze(-1)
        weights = F.softmax(logits, dim=1)
        summary = torch.sum(weights.unsqueeze(-1) * normalized, dim=1)
        return summary, weights


class E2SplitAttentionProportionModel(nn.Module):
    """Pool CLS/registers and spatial tokens separately, then predict proportions."""

    def __init__(
        self,
        token_dim: int,
        num_classes: int,
        attention_hidden_dim: int = 128,
        head_hidden_dim: int = 384,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_classes = int(num_classes)
        self.special_pool = AttentionPool(
            token_dim=self.token_dim,
            hidden_dim=attention_hidden_dim,
            dropout=dropout,
        )
        self.spatial_pool = AttentionPool(
            token_dim=self.token_dim,
            hidden_dim=attention_hidden_dim,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.token_dim * 2),
            nn.Linear(self.token_dim * 2, int(head_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(head_hidden_dim), self.num_classes),
        )

    def forward(
        self,
        spatial_tokens: torch.Tensor,
        special_tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if spatial_tokens.ndim != 3 or special_tokens.ndim != 3:
            raise ValueError(
                "Se esperaban spatial [B,T,D] y special [B,S,D], se obtuvo "
                f"{spatial_tokens.shape} y {special_tokens.shape}"
            )
        if spatial_tokens.shape[0] != special_tokens.shape[0]:
            raise ValueError(
                "Batch incompatible entre spatial y special tokens: "
                f"{spatial_tokens.shape[0]} != {special_tokens.shape[0]}"
            )
        if spatial_tokens.shape[2] != self.token_dim or special_tokens.shape[2] != self.token_dim:
            raise ValueError(
                "Dimensiones de token incompatibles: "
                f"{spatial_tokens.shape[2]} y {special_tokens.shape[2]} "
                f"!= {self.token_dim}"
            )

        special_summary, special_attention = self.special_pool(special_tokens)
        spatial_summary, spatial_attention = self.spatial_pool(spatial_tokens)
        fused = torch.cat([special_summary, spatial_summary], dim=-1)
        logits = self.head(fused)
        chip_probs = F.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "chip_probs": chip_probs,
            "special_attention": special_attention,
            "spatial_attention": spatial_attention,
            "special_summary": special_summary,
            "spatial_summary": spatial_summary,
        }
