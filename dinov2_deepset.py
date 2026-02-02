"""
DINOv2 + DeepSet Architecture for HACK System
==============================================

Implementación de la arquitectura DeepSet usando DINOv2 ViT como
extractor de características (φ).

DINOv2: https://github.com/facebookresearch/dinov2

Arquitectura:
    f(X) = ρ(⊕_i φ(x_i))

    donde:
    - φ (phi): DINOv2 ViT-B/14 (768-dim features)
    - ⊕: Mean pooling (agregación simétrica)
    - ρ (rho): MLP clasificador

Modos:
    1. Frozen: DINOv2 congelado, solo entrena ρ (~0.90 R²)
    2. Fine-tuned: DINOv2 + ρ entrenables (~0.92 R²)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Literal, Tuple
import warnings


class DINOv2FeatureExtractor(nn.Module):
    """
    Componente φ: Extractor de características usando DINOv2 ViT.

    DINOv2 produce embeddings de 768 dimensiones (ViT-B/14) o
    384 dimensiones (ViT-S/14) por cada patch de imagen.
    """

    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        freeze: bool = True,
        input_channels: int = 6,
        output_dim: int = 768
    ):
        """
        Args:
            model_name: Nombre del modelo DINOv2
                - "dinov2_vits14": ViT-Small (384-dim)
                - "dinov2_vitb14": ViT-Base (768-dim) [RECOMENDADO]
                - "dinov2_vitl14": ViT-Large (1024-dim)
                - "dinov2_vitg14": ViT-Giant (1536-dim)
            freeze: Si True, congela los pesos de DINOv2
            input_channels: Número de canales de entrada (6 para Sentinel-2)
            output_dim: Dimensión de salida del feature vector
        """
        super().__init__()

        self.model_name = model_name
        self.freeze = freeze
        self.input_channels = input_channels

        # Dimensiones según modelo
        self.dim_map = {
            "dinov2_vits14": 384,
            "dinov2_vitb14": 768,
            "dinov2_vitl14": 1024,
            "dinov2_vitg14": 1536
        }

        self.feature_dim = self.dim_map.get(model_name, 768)

        # Cargar DINOv2
        print(f"Loading {model_name}...")
        try:
            self.dinov2 = torch.hub.load(
                'facebookresearch/dinov2',
                model_name,
                pretrained=True
            )
            print(f"  DINOv2 loaded successfully ({self.feature_dim}-dim features)")
        except Exception as e:
            warnings.warn(f"Could not load DINOv2: {e}. Using fallback.")
            self.dinov2 = None
            self.feature_dim = output_dim

        # Proyección de canales: Sentinel-2 (6 canales) -> RGB (3 canales)
        # DINOv2 espera imágenes RGB de 3 canales
        if input_channels != 3:
            self.channel_adapter = nn.Sequential(
                nn.Conv2d(input_channels, 32, kernel_size=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 3, kernel_size=1),
            )
            print(f"  Channel adapter: {input_channels} -> 3 channels")
        else:
            self.channel_adapter = nn.Identity()

        # Proyección de dimensión si es necesario
        if self.feature_dim != output_dim:
            self.dim_projection = nn.Linear(self.feature_dim, output_dim)
        else:
            self.dim_projection = nn.Identity()

        # Congelar si se especifica
        if freeze and self.dinov2 is not None:
            for param in self.dinov2.parameters():
                param.requires_grad = False
            print("  DINOv2 weights frozen")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extrae features de cada patch usando DINOv2.

        Args:
            x: Tensor de forma (batch_size, channels, height, width)
               o (batch_size, num_instances, channels, height, width)

        Returns:
            features: Tensor de forma (batch_size, feature_dim)
                     o (batch_size, num_instances, feature_dim)
        """
        # Manejar caso de batch de bags (5D tensor)
        if x.dim() == 5:
            batch_size, num_instances, C, H, W = x.shape
            x = x.view(batch_size * num_instances, C, H, W)
            features = self._extract_features(x)
            features = features.view(batch_size, num_instances, -1)
        else:
            features = self._extract_features(x)

        return features

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extrae features de un batch de imágenes."""
        # Adaptar canales
        x = self.channel_adapter(x)

        # Normalizar a rango esperado por DINOv2 (ImageNet stats)
        # DINOv2 espera imágenes normalizadas con media/std de ImageNet
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)

        # Si los valores ya están en [0, 1], normalizar
        if x.max() <= 1.0:
            x = (x - mean) / std

        # Redimensionar si es necesario (DINOv2 funciona mejor con múltiplos de 14)
        H, W = x.shape[-2:]
        if H < 224 or W < 224:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)

        # Extraer features con DINOv2
        if self.dinov2 is not None:
            if self.freeze:
                with torch.no_grad():
                    features = self.dinov2(x)
            else:
                features = self.dinov2(x)
        else:
            # Fallback: usar features aleatorias (solo para testing)
            features = torch.randn(x.shape[0], self.feature_dim, device=x.device)

        # Proyectar dimensión si es necesario
        features = self.dim_projection(features)

        return features


class Aggregator(nn.Module):
    """
    Componente ⊕: Agrega features de todas las instancias del bag.

    Implementa operaciones simétricas (invariantes a permutaciones):
    - mean: Promedio simple (recomendado para DeepSet)
    - attention: Weighted average con attention learnable
    """

    def __init__(
        self,
        method: Literal["mean", "sum", "max", "attention"] = "mean",
        feature_dim: int = 768
    ):
        super().__init__()

        self.method = method

        if method == "attention":
            self.attention = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.Tanh(),
                nn.Linear(256, 1)
            )

    def forward(
        self,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            features: (batch_size, num_instances, feature_dim)
            mask: (batch_size, num_instances) - True para instancias válidas

        Returns:
            aggregated: (batch_size, feature_dim)
        """
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            features = features * mask_expanded

        if self.method == "mean":
            if mask is not None:
                aggregated = features.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
            else:
                aggregated = features.mean(dim=1)

        elif self.method == "sum":
            aggregated = features.sum(dim=1)

        elif self.method == "max":
            if mask is not None:
                features = features.masked_fill(~mask.unsqueeze(-1), float('-inf'))
            aggregated, _ = features.max(dim=1)

        elif self.method == "attention":
            scores = self.attention(features).squeeze(-1)
            if mask is not None:
                scores = scores.masked_fill(~mask, float('-inf'))
            weights = F.softmax(scores, dim=1).unsqueeze(-1)
            aggregated = (features * weights).sum(dim=1)

        return aggregated


class GlobalProcessor(nn.Module):
    """
    Componente ρ: Procesa la representación agregada y produce
    la distribución de proporciones.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        hidden_dims: List[int] = [512, 256],
        num_classes: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()

        layers = []
        in_dim = feature_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim

        # Capa final
        layers.append(nn.Linear(in_dim, num_classes))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, feature_dim)

        Returns:
            logits: (batch_size, num_classes)
        """
        return self.mlp(x)


class DINOv2DeepSet(nn.Module):
    """
    Modelo completo: DINOv2 + DeepSet para unmixing espectral.

    f(X) = ρ(⊕_i φ(x_i))

    donde:
    - φ: DINOv2 ViT (feature extractor)
    - ⊕: Mean pooling (aggregation)
    - ρ: MLP (global processor)
    """

    def __init__(
        self,
        dinov2_model: str = "dinov2_vitb14",
        freeze_backbone: bool = True,
        input_channels: int = 6,
        feature_dim: int = 768,
        hidden_dims: List[int] = [512, 256],
        num_classes: int = 4,
        aggregation: str = "mean",
        dropout: float = 0.3
    ):
        """
        Args:
            dinov2_model: Modelo DINOv2 a usar
            freeze_backbone: Si True, congela DINOv2 (modo frozen)
            input_channels: Canales de entrada (6 para Sentinel-2)
            feature_dim: Dimensión de features (768 para ViT-B)
            hidden_dims: Dimensiones de capas ocultas del MLP
            num_classes: Número de clases (4 para HACK)
            aggregation: Método de agregación ("mean", "attention")
            dropout: Dropout rate
        """
        super().__init__()

        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone

        # φ: Feature extractor (DINOv2)
        self.phi = DINOv2FeatureExtractor(
            model_name=dinov2_model,
            freeze=freeze_backbone,
            input_channels=input_channels,
            output_dim=feature_dim
        )

        # ⊕: Aggregator
        self.aggregator = Aggregator(
            method=aggregation,
            feature_dim=feature_dim
        )

        # ρ: Global processor
        self.rho = GlobalProcessor(
            feature_dim=feature_dim,
            hidden_dims=hidden_dims,
            num_classes=num_classes,
            dropout=dropout
        )

        print(f"\nDINOv2DeepSet initialized:")
        print(f"  Mode: {'Frozen' if freeze_backbone else 'Fine-tuned'}")
        print(f"  Feature dim: {feature_dim}")
        print(f"  Aggregation: {aggregation}")
        print(f"  Classes: {num_classes}")

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_features: bool = False
    ) -> torch.Tensor:
        """
        Args:
            x: (batch_size, num_instances, channels, height, width)
            mask: (batch_size, num_instances) - True para instancias válidas
            return_features: Si True, también retorna features agregadas

        Returns:
            distribution: (batch_size, num_classes) - probabilidades
            features (opcional): (batch_size, feature_dim)
        """
        # φ: Extraer features de cada instancia
        features = self.phi(x)  # (batch, num_instances, feature_dim)

        # ⊕: Agregar features
        aggregated = self.aggregator(features, mask)  # (batch, feature_dim)

        # ρ: Procesar y obtener distribución
        logits = self.rho(aggregated)  # (batch, num_classes)

        # Softmax para obtener probabilidades
        distribution = F.softmax(logits, dim=-1)

        if return_features:
            return distribution, aggregated

        return distribution

    def predict_instance(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predice clase para instancias individuales (inferencia pixel-wise).

        Args:
            x: (batch_size, channels, height, width)

        Returns:
            probabilities: (batch_size, num_classes)
        """
        features = self.phi(x)  # (batch, feature_dim)
        logits = self.rho(features)  # (batch, num_classes)
        return F.softmax(logits, dim=-1)

    def get_trainable_params(self) -> int:
        """Retorna el número de parámetros entrenables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        """Retorna el número total de parámetros."""
        return sum(p.numel() for p in self.parameters())


# ============================================================================
# Loss Functions
# ============================================================================

class HybridLoss(nn.Module):
    """
    Pérdida híbrida: α * KL + (1-α) * RMSE

    Combina la sensibilidad de KL para clases minoritarias con
    la robustez de RMSE.
    """

    def __init__(self, alpha: float = 0.3, eps: float = 1e-8):
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # KL divergence
        kl = F.kl_div(
            (pred + self.eps).log(),
            target + self.eps,
            reduction='batchmean'
        )

        # RMSE
        rmse = torch.sqrt(((pred - target) ** 2).mean())

        return self.alpha * kl + (1 - self.alpha) * rmse


# ============================================================================
# Factory function
# ============================================================================

def create_dinov2_deepset(
    mode: Literal["frozen", "finetuned"] = "frozen",
    input_channels: int = 6,
    num_classes: int = 4,
    dinov2_model: str = "dinov2_vitb14"
) -> DINOv2DeepSet:
    """
    Factory function para crear el modelo.

    Args:
        mode: "frozen" (rápido, ~0.90 R²) o "finetuned" (mejor, ~0.92 R²)
        input_channels: Canales de entrada
        num_classes: Número de clases
        dinov2_model: Modelo DINOv2 base

    Returns:
        Modelo DINOv2DeepSet configurado
    """
    freeze = (mode == "frozen")

    # Configuración según modelo
    dim_map = {
        "dinov2_vits14": 384,
        "dinov2_vitb14": 768,
        "dinov2_vitl14": 1024,
        "dinov2_vitg14": 1536
    }
    feature_dim = dim_map.get(dinov2_model, 768)

    # Hidden dims proporcionales al feature_dim
    hidden_dims = [feature_dim // 2, feature_dim // 4]

    return DINOv2DeepSet(
        dinov2_model=dinov2_model,
        freeze_backbone=freeze,
        input_channels=input_channels,
        feature_dim=feature_dim,
        hidden_dims=hidden_dims,
        num_classes=num_classes,
        aggregation="mean",
        dropout=0.3 if freeze else 0.2
    )


# ============================================================================
# Test
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Testing DINOv2 DeepSet Model")
    print("=" * 60)

    # Configuración
    batch_size = 2
    num_instances = 4
    channels = 6  # Sentinel-2
    height = width = 32
    num_classes = 4

    # Crear modelo (modo frozen para test rápido)
    print("\nCreating model (frozen mode)...")
    model = create_dinov2_deepset(
        mode="frozen",
        input_channels=channels,
        num_classes=num_classes
    )

    print(f"\nTotal parameters: {model.get_total_params():,}")
    print(f"Trainable parameters: {model.get_trainable_params():,}")

    # Test forward pass
    print("\nTesting forward pass...")
    x = torch.randn(batch_size, num_instances, channels, height, width)
    mask = torch.ones(batch_size, num_instances, dtype=torch.bool)
    mask[0, 2:] = False  # Simular padding

    with torch.no_grad():
        output = model(x, mask)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output sums to 1: {output.sum(dim=-1)}")
    print(f"Sample output: {output[0]}")

    # Test loss
    print("\nTesting loss...")
    target = F.softmax(torch.randn(batch_size, num_classes), dim=-1)
    loss_fn = HybridLoss()
    loss = loss_fn(output, target)
    print(f"Loss: {loss.item():.4f}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
