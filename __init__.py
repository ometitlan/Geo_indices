"""
HACK System Models
==================

Arquitecturas disponibles:
- DeepSetModel: Modelo base con ResNet backbone
- DINOv2DeepSet: Modelo con DINOv2 ViT como feature extractor (RECOMENDADO)
"""

from .deepset import DeepSetModel, ProportionLoss, HybridLoss

# DINOv2 (requiere torch.hub)
try:
    from .dinov2_deepset import (
        DINOv2DeepSet,
        DINOv2FeatureExtractor,
        create_dinov2_deepset,
        HybridLoss as DINOv2HybridLoss
    )
    HAS_DINOV2 = True
except ImportError:
    HAS_DINOV2 = False


__all__ = [
    'DeepSetModel',
    'ProportionLoss',
    'HybridLoss',
    'DINOv2DeepSet',
    'create_dinov2_deepset',
    'HAS_DINOV2'
]
