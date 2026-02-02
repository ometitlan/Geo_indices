"""
DeepSet Architecture for HACK System
=====================================

Arquitectura invariante a permutaciones para aprendizaje desde proporciones agregadas.

Componentes:
- φ (phi): Extractor de características (CNN backbone)
- ⊕ (aggregation): Pooling simétrico (mean/sum/max/attention)
- ρ (rho): Procesador global (MLP)

La composición f(X) = ρ(⊕_i φ(x_i)) es invariante a permutaciones.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, List, Literal


class FeatureExtractor(nn.Module):
    """
    Componente φ: Extrae características de cada instancia (patch).
    
    Usa un backbone preentrenado (ResNet, DINOv2, etc.) con pesos compartidos
    para todas las instancias del bag.
    """
    
    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze: bool = False,
        input_channels: int = 4,  # RGBI
        feature_dim: int = 512
    ):
        super().__init__()
        
        self.backbone_name = backbone
        self.feature_dim = feature_dim
        
        # Cargar backbone
        if backbone == "resnet18":
            self.backbone = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            backbone_out_dim = 512
            
        elif backbone == "resnet34":
            self.backbone = models.resnet34(
                weights=models.ResNet34_Weights.DEFAULT if pretrained else None
            )
            backbone_out_dim = 512
            
        elif backbone == "resnet50":
            self.backbone = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT if pretrained else None
            )
            backbone_out_dim = 2048
            
        elif backbone.startswith("dinov2"):
            # DINOv2 requiere instalación adicional
            # pip install torch torchvision
            try:
                if backbone == "dinov2_small":
                    self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
                    backbone_out_dim = 384
                elif backbone == "dinov2_base":
                    self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
                    backbone_out_dim = 768
                else:
                    raise ValueError(f"Unknown DINOv2 variant: {backbone}")
            except Exception as e:
                print(f"Warning: Could not load DINOv2, falling back to ResNet18: {e}")
                self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                backbone_out_dim = 512
                backbone = "resnet18"
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Modificar primera capa si tenemos más de 3 canales (RGBI)
        if input_channels != 3:
            if backbone.startswith("resnet"):
                # Copiar pesos de los 3 primeros canales y promediar para el 4to
                old_conv = self.backbone.conv1
                new_conv = nn.Conv2d(
                    input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
                )
                with torch.no_grad():
                    new_conv.weight[:, :3] = old_conv.weight
                    if input_channels > 3:
                        # Inicializar canal extra como promedio de los existentes
                        new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True)
                self.backbone.conv1 = new_conv
            elif backbone.startswith("dinov2"):
                # DINOv2 espera 3 canales, necesitamos proyectar
                self.input_proj = nn.Conv2d(input_channels, 3, kernel_size=1)
        
        # Remover capa fully connected final (solo queremos features)
        if backbone.startswith("resnet"):
            self.backbone.fc = nn.Identity()
        
        # Proyección a dimensión deseada si es diferente
        if backbone_out_dim != feature_dim:
            self.projection = nn.Linear(backbone_out_dim, feature_dim)
        else:
            self.projection = nn.Identity()
        
        # Congelar backbone si se especifica
        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor de forma (batch_size, channels, height, width)
               o (batch_size, num_instances, channels, height, width)
        
        Returns:
            features: Tensor de forma (batch_size, feature_dim)
                     o (batch_size, num_instances, feature_dim)
        """
        # Manejar caso de batch de bags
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
        # Proyectar si necesario (para DINOv2 con más de 3 canales)
        if hasattr(self, 'input_proj'):
            x = self.input_proj(x)
        
        # Pasar por backbone
        features = self.backbone(x)
        
        # Proyectar a dimensión deseada
        features = self.projection(features)
        
        return features


class Aggregator(nn.Module):
    """
    Componente ⊕: Agrega features de todas las instancias del bag.
    
    Debe ser una operación simétrica (invariante a permutaciones).
    """
    
    def __init__(
        self,
        method: Literal["mean", "sum", "max", "attention"] = "mean",
        feature_dim: int = 512
    ):
        super().__init__()
        
        self.method = method
        
        if method == "attention":
            # Attention pooling: aprende a ponderar instancias
            self.attention = nn.Sequential(
                nn.Linear(feature_dim, 128),
                nn.Tanh(),
                nn.Linear(128, 1)
            )
    
    def forward(
        self,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            features: Tensor de forma (batch_size, num_instances, feature_dim)
            mask: Tensor booleano de forma (batch_size, num_instances)
                  True para instancias válidas, False para padding
        
        Returns:
            aggregated: Tensor de forma (batch_size, feature_dim)
        """
        if mask is not None:
            # Expandir mask para broadcasting
            mask_expanded = mask.unsqueeze(-1).float()
            features = features * mask_expanded
        
        if self.method == "mean":
            if mask is not None:
                # Promedio solo sobre instancias válidas
                aggregated = features.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
            else:
                aggregated = features.mean(dim=1)
                
        elif self.method == "sum":
            aggregated = features.sum(dim=1)
            
        elif self.method == "max":
            if mask is not None:
                # Poner -inf en posiciones de padding antes del max
                features = features.masked_fill(~mask.unsqueeze(-1), float('-inf'))
            aggregated, _ = features.max(dim=1)
            
        elif self.method == "attention":
            # Calcular scores de atención
            scores = self.attention(features).squeeze(-1)  # (batch, num_instances)
            
            if mask is not None:
                scores = scores.masked_fill(~mask, float('-inf'))
            
            weights = F.softmax(scores, dim=1).unsqueeze(-1)  # (batch, num_instances, 1)
            aggregated = (features * weights).sum(dim=1)
        
        else:
            raise ValueError(f"Unknown aggregation method: {self.method}")
        
        return aggregated


class GlobalProcessor(nn.Module):
    """
    Componente ρ: Procesa la representación agregada y produce distribución de clases.
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dims: List[int] = [256, 128],
        num_classes: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()
        
        layers = []
        in_dim = feature_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        # Capa final (sin activación, softmax se aplica en la pérdida o después)
        layers.append(nn.Linear(in_dim, num_classes))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor de forma (batch_size, feature_dim)
        
        Returns:
            logits: Tensor de forma (batch_size, num_classes)
        """
        return self.mlp(x)


class DeepSetModel(nn.Module):
    """
    Modelo DeepSet completo: f(X) = ρ(⊕_i φ(x_i))
    
    Procesa un bag de instancias y produce una distribución de proporciones.
    """
    
    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        input_channels: int = 4,
        feature_dim: int = 512,
        hidden_dims: List[int] = [256, 128],
        num_classes: int = 4,
        aggregation: str = "mean",
        dropout: float = 0.3
    ):
        super().__init__()
        
        # Componentes del DeepSet
        self.phi = FeatureExtractor(
            backbone=backbone,
            pretrained=pretrained,
            freeze=freeze_backbone,
            input_channels=input_channels,
            feature_dim=feature_dim
        )
        
        self.aggregator = Aggregator(
            method=aggregation,
            feature_dim=feature_dim
        )
        
        self.rho = GlobalProcessor(
            feature_dim=feature_dim,
            hidden_dims=hidden_dims,
            num_classes=num_classes,
            dropout=dropout
        )
        
        self.num_classes = num_classes
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_instance_logits: bool = False
    ) -> torch.Tensor:
        """
        Args:
            x: Tensor de forma (batch_size, num_instances, channels, height, width)
            mask: Tensor booleano de forma (batch_size, num_instances)
            return_instance_logits: Si True, también retorna logits por instancia
        
        Returns:
            distribution: Tensor de forma (batch_size, num_classes) con probabilidades
            instance_logits (opcional): Tensor de forma (batch_size, num_instances, num_classes)
        """
        # φ: Extraer features de cada instancia
        features = self.phi(x)  # (batch, num_instances, feature_dim)
        
        # ⊕: Agregar features
        aggregated = self.aggregator(features, mask)  # (batch, feature_dim)
        
        # ρ: Procesar y obtener distribución
        logits = self.rho(aggregated)  # (batch, num_classes)
        
        # Aplicar softmax para obtener probabilidades
        distribution = F.softmax(logits, dim=-1)
        
        if return_instance_logits:
            # También calcular logits por instancia (para validación per-patch)
            batch_size, num_instances, _ = features.shape
            features_flat = features.view(-1, features.shape[-1])
            instance_logits = self.rho(features_flat)
            instance_logits = instance_logits.view(batch_size, num_instances, -1)
            return distribution, instance_logits
        
        return distribution
    
    def predict_instance(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predice clase para instancias individuales (para inferencia).
        
        Args:
            x: Tensor de forma (batch_size, channels, height, width)
        
        Returns:
            probabilities: Tensor de forma (batch_size, num_classes)
        """
        features = self.phi(x)  # (batch, feature_dim)
        logits = self.rho(features)  # (batch, num_classes)
        return F.softmax(logits, dim=-1)


# ============================================================================
# Funciones de pérdida
# ============================================================================

class HybridLoss(nn.Module):
    """
    Pérdida híbrida: α * KL + (1-α) * RMSE
    
    Combina la sensibilidad de KL para clases minoritarias con la
    robustez de RMSE para errores uniformes.
    """
    
    def __init__(self, alpha: float = 0.3, eps: float = 1e-8):
        super().__init__()
        self.alpha = alpha
        self.eps = eps
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: Distribución predicha (batch_size, num_classes)
            target: Distribución objetivo (batch_size, num_classes)
        
        Returns:
            loss: Escalar
        """
        # KL divergence: sum(target * log(target / pred))
        kl = F.kl_div(
            (pred + self.eps).log(),
            target + self.eps,
            reduction='batchmean'
        )
        
        # RMSE
        rmse = torch.sqrt(((pred - target) ** 2).mean(dim=-1)).mean()
        
        return self.alpha * kl + (1 - self.alpha) * rmse


class ProportionLoss(nn.Module):
    """
    Wrapper para diferentes funciones de pérdida sobre proporciones.
    """
    
    def __init__(
        self,
        loss_type: str = "hybrid",
        alpha: float = 0.3,
        eps: float = 1e-8
    ):
        super().__init__()
        
        self.loss_type = loss_type
        self.eps = eps
        
        if loss_type == "hybrid":
            self.loss_fn = HybridLoss(alpha=alpha, eps=eps)
        elif loss_type == "kl":
            self.loss_fn = lambda p, t: F.kl_div(
                (p + eps).log(), t + eps, reduction='batchmean'
            )
        elif loss_type == "mse":
            self.loss_fn = nn.MSELoss()
        elif loss_type == "rmse":
            self.loss_fn = lambda p, t: torch.sqrt(((p - t) ** 2).mean())
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(pred, target)


# ============================================================================
# Test
# ============================================================================

if __name__ == "__main__":
    # Test básico
    print("Testing DeepSet model...")
    
    # Configuración
    batch_size = 4
    num_instances = 16
    channels = 4  # RGBI
    height = width = 32
    num_classes = 4
    
    # Crear modelo
    model = DeepSetModel(
        backbone="resnet18",
        pretrained=True,
        input_channels=channels,
        num_classes=num_classes
    )
    
    # Datos de prueba
    x = torch.randn(batch_size, num_instances, channels, height, width)
    target = F.softmax(torch.randn(batch_size, num_classes), dim=-1)
    
    # Forward pass
    pred = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {pred.shape}")
    print(f"Output sums to 1: {pred.sum(dim=-1)}")
    
    # Test loss
    loss_fn = ProportionLoss(loss_type="hybrid")
    loss = loss_fn(pred, target)
    print(f"Loss: {loss.item():.4f}")
    
    # Test backward
    loss.backward()
    print("Backward pass successful!")
    
    # Test predicción individual
    single_patch = torch.randn(1, channels, height, width)
    single_pred = model.predict_instance(single_patch)
    print(f"Single patch prediction: {single_pred}")
    
    print("\nAll tests passed!")
