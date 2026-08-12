"""Losses for E2 cached-feature proportion learning."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_simplex(values: torch.Tensor, epsilon: float) -> torch.Tensor:
    return values / values.sum(dim=-1, keepdim=True).clamp_min(epsilon)


def _jensen_shannon(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    predictions = predictions.clamp_min(epsilon)
    targets = targets.clamp_min(epsilon)
    mixture = 0.5 * (predictions + targets)
    kl_target = torch.sum(
        targets * (torch.log(targets) - torch.log(mixture)),
        dim=-1,
    )
    kl_prediction = torch.sum(
        predictions * (torch.log(predictions) - torch.log(mixture)),
        dim=-1,
    )
    return 0.5 * (kl_target + kl_prediction).mean()


class SmoothL1RMSEProportionLoss(nn.Module):
    """Weighted SmoothL1 and RMSE over simplex-valued predictions."""

    def __init__(
        self,
        smooth_l1_weight: float = 0.7,
        rmse_weight: float = 0.3,
        beta: float = 0.05,
        epsilon: float = 1e-8,
    ):
        super().__init__()
        total = float(smooth_l1_weight) + float(rmse_weight)
        if total <= 0:
            raise ValueError("Los pesos de perdida deben sumar mas de cero")
        self.smooth_l1_weight = float(smooth_l1_weight) / total
        self.rmse_weight = float(rmse_weight) / total
        self.beta = float(beta)
        self.epsilon = float(epsilon)

    def component_tensors(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        smooth_l1 = F.smooth_l1_loss(
            predictions,
            targets,
            beta=self.beta,
            reduction="mean",
        )
        rmse = torch.sqrt(torch.mean((predictions - targets) ** 2) + self.epsilon)
        mae = torch.mean(torch.abs(predictions - targets))
        return {"smooth_l1": smooth_l1, "rmse": rmse, "mae": mae}

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        components = self.component_tensors(predictions, targets)
        return self.loss_from_components(components)

    def loss_from_components(self, components: Dict[str, torch.Tensor]) -> torch.Tensor:
        return (
            self.smooth_l1_weight * components["smooth_l1"]
            + self.rmse_weight * components["rmse"]
        )

    def components(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        with torch.no_grad():
            values = self.component_tensors(predictions, targets)
            return {name: float(value.item()) for name, value in values.items()}


class JensenShannonRMSEProportionLoss(nn.Module):
    """Stable distribution divergence combined with fraction RMSE."""

    def __init__(
        self,
        js_weight: float = 0.7,
        rmse_weight: float = 0.3,
        epsilon: float = 1e-7,
    ):
        super().__init__()
        total = float(js_weight) + float(rmse_weight)
        if total <= 0:
            raise ValueError("Los pesos de perdida deben sumar mas de cero")
        self.js_weight = float(js_weight) / total
        self.rmse_weight = float(rmse_weight) / total
        self.epsilon = float(epsilon)

    def component_tensors(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        predictions = _normalize_simplex(predictions, self.epsilon)
        targets = _normalize_simplex(targets, self.epsilon)
        js = _jensen_shannon(predictions, targets, self.epsilon)
        rmse = torch.sqrt(torch.mean((predictions - targets) ** 2) + self.epsilon)
        mae = torch.mean(torch.abs(predictions - targets))
        return {"js": js, "rmse": rmse, "mae": mae}

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        components = self.component_tensors(predictions, targets)
        return self.loss_from_components(components)

    def loss_from_components(self, components: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.js_weight * components["js"] + self.rmse_weight * components["rmse"]

    def components(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        with torch.no_grad():
            values = self.component_tensors(predictions, targets)
            return {name: float(value.item()) for name, value in values.items()}


class JensenShannonSmoothL1BiasProportionLoss(nn.Module):
    """Robust weak-label loss for noisy NLCD chip proportions.

    The optimized target can be mildly smoothed, but reported RMSE/MAE remain
    measured against the original normalized target so validation keeps its
    usual interpretation.
    """

    def __init__(
        self,
        js_weight: float = 0.55,
        smooth_l1_weight: float = 0.35,
        class_bias_weight: float = 0.10,
        label_smoothing: float = 0.03,
        beta: float = 0.05,
        epsilon: float = 1e-7,
    ):
        super().__init__()
        total = (
            float(js_weight)
            + float(smooth_l1_weight)
            + float(class_bias_weight)
        )
        if total <= 0:
            raise ValueError("Los pesos de perdida deben sumar mas de cero")
        if not 0.0 <= float(label_smoothing) < 1.0:
            raise ValueError("label_smoothing debe estar en [0, 1)")
        self.js_weight = float(js_weight) / total
        self.smooth_l1_weight = float(smooth_l1_weight) / total
        self.class_bias_weight = float(class_bias_weight) / total
        self.label_smoothing = float(label_smoothing)
        self.beta = float(beta)
        self.epsilon = float(epsilon)

    def smooth_targets(self, targets: torch.Tensor) -> torch.Tensor:
        targets = _normalize_simplex(targets, self.epsilon)
        if self.label_smoothing <= 0:
            return targets
        num_classes = targets.shape[-1]
        uniform = torch.full_like(targets, 1.0 / num_classes)
        return (1.0 - self.label_smoothing) * targets + self.label_smoothing * uniform

    def component_tensors(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        predictions = _normalize_simplex(predictions, self.epsilon)
        targets = _normalize_simplex(targets, self.epsilon)
        smoothed_targets = self.smooth_targets(targets)

        js = _jensen_shannon(predictions, smoothed_targets, self.epsilon)
        smooth_l1 = F.smooth_l1_loss(
            predictions,
            smoothed_targets,
            beta=self.beta,
            reduction="mean",
        )
        class_bias = torch.mean(
            (predictions.mean(dim=0) - smoothed_targets.mean(dim=0)) ** 2
        )
        rmse = torch.sqrt(torch.mean((predictions - targets) ** 2) + self.epsilon)
        mae = torch.mean(torch.abs(predictions - targets))
        return {
            "js": js,
            "smooth_l1": smooth_l1,
            "class_bias": class_bias,
            "rmse": rmse,
            "mae": mae,
        }

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        components = self.component_tensors(predictions, targets)
        return self.loss_from_components(components)

    def loss_from_components(self, components: Dict[str, torch.Tensor]) -> torch.Tensor:
        return (
            self.js_weight * components["js"]
            + self.smooth_l1_weight * components["smooth_l1"]
            + self.class_bias_weight * components["class_bias"]
        )

    def components(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        with torch.no_grad():
            values = self.component_tensors(predictions, targets)
            return {name: float(value.item()) for name, value in values.items()}
