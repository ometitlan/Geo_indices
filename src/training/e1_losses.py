"""Losses for E1 land-cover proportion learning."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class KLRMSEProportionLoss(nn.Module):
    """Hybrid KL + RMSE loss for probability distributions."""

    def __init__(self, kl_weight: float = 0.5, rmse_weight: float = 0.5, epsilon: float = 1e-8):
        super().__init__()
        self.kl_weight = float(kl_weight)
        self.rmse_weight = float(rmse_weight)
        self.epsilon = float(epsilon)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets / torch.clamp(targets.sum(dim=1, keepdim=True), min=self.epsilon)
        predictions = predictions / torch.clamp(predictions.sum(dim=1, keepdim=True), min=self.epsilon)
        predictions = torch.clamp(predictions, min=self.epsilon)
        targets = torch.clamp(targets, min=self.epsilon)

        kl = torch.sum(targets * (torch.log(targets) - torch.log(predictions)), dim=1).mean()
        rmse = torch.sqrt(torch.mean((predictions - targets) ** 2, dim=1) + self.epsilon).mean()
        return self.kl_weight * kl + self.rmse_weight * rmse

    def components(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        with torch.no_grad():
            targets = targets / torch.clamp(targets.sum(dim=1, keepdim=True), min=self.epsilon)
            predictions = predictions / torch.clamp(predictions.sum(dim=1, keepdim=True), min=self.epsilon)
            predictions = torch.clamp(predictions, min=self.epsilon)
            targets = torch.clamp(targets, min=self.epsilon)
            kl = torch.sum(targets * (torch.log(targets) - torch.log(predictions)), dim=1).mean()
            rmse = torch.sqrt(torch.mean((predictions - targets) ** 2, dim=1) + self.epsilon).mean()
            return {"kl": float(kl.item()), "rmse": float(rmse.item())}
