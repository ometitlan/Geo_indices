"""
Dataset para Sistema HACK - Unmixing Espectral
===============================================

Maneja bags de patches con sus proporciones correspondientes.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Dict, List, Callable
from pathlib import Path
import pickle


class SpectralUnmixingDataset(Dataset):
    """
    Dataset para entrenamiento del Sistema HACK en unmixing espectral.

    Soporta dos formatos:
    1. Formato NPY (nuevo): patches/{split}_patches.npy y patches/{split}_proportions.npy
    2. Formato NPZ (legacy): bags/bag_00000.npz, bags/bag_00001.npz, ...
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        max_instances: int = 64,
        normalize: bool = True,
        mean: List[float] = None,
        std: List[float] = None
    ):
        """
        Args:
            data_dir: Directorio con datos procesados
            split: "train", "val", o "test"
            transform: Transformaciones de augmentación
            max_instances: Número máximo de patches por bag (para padding)
            normalize: Si normalizar las imágenes
            mean: Media por canal para normalización
            std: Desviación estándar por canal
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.max_instances = max_instances
        self.normalize = normalize
        self.format = None  # 'npy' o 'npz'

        # Cargar metadata
        metadata_path = self.data_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path) as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}

        # Detectar formato y cargar datos
        npy_patches = self.data_dir / "patches" / f"{split}_patches.npy"
        npy_proportions = self.data_dir / "patches" / f"{split}_proportions.npy"

        if npy_patches.exists() and npy_proportions.exists():
            # Formato NPY (nuevo) - cargar todo en memoria
            self.format = 'npy'
            self.patches = np.load(npy_patches)  # (N, C, H, W)
            self.proportions = np.load(npy_proportions)  # (N, num_classes)

            # Configurar normalización basada en número de canales
            n_channels = self.patches.shape[1]
            if mean is None:
                mean = [0.5] * n_channels
            if std is None:
                std = [0.25] * n_channels

            self.mean = torch.tensor(mean[:n_channels]).view(-1, 1, 1)
            self.std = torch.tensor(std[:n_channels]).view(-1, 1, 1)

            print(f"Loaded {len(self.patches)} samples for {split} split (NPY format)")
            print(f"  Patch shape: {self.patches.shape[1:]} (C, H, W)")
            print(f"  Classes: {self.proportions.shape[1]}")

        else:
            # Formato NPZ (legacy)
            self.format = 'npz'
            if mean is None:
                mean = [0.485, 0.456, 0.406, 0.5]
            if std is None:
                std = [0.229, 0.224, 0.225, 0.25]

            self.mean = torch.tensor(mean).view(-1, 1, 1)
            self.std = torch.tensor(std).view(-1, 1, 1)

            # Cargar lista de bags para este split
            split_file = self.data_dir / "splits" / f"{split}.txt"
            if split_file.exists():
                with open(split_file) as f:
                    self.bag_ids = [line.strip() for line in f.readlines()]
            else:
                bags_dir = self.data_dir / "bags"
                if bags_dir.exists():
                    self.bag_ids = [f.stem for f in bags_dir.glob("*.npz")]
                else:
                    self.bag_ids = []

            print(f"Loaded {len(self.bag_ids)} bags for {split} split (NPZ format)")

    def __len__(self) -> int:
        if self.format == 'npy':
            return len(self.patches)
        else:
            return len(self.bag_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            patches: Tensor (max_instances, C, H, W) o (C, H, W) para formato npy
            proportions: Tensor (num_classes,)
            mask: Tensor booleano (max_instances,) indicando patches válidos
        """
        if self.format == 'npy':
            return self._getitem_npy(idx)
        else:
            return self._getitem_npz(idx)

    def _getitem_npy(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Carga un sample del formato NPY (un patch por bag)."""
        patch = torch.from_numpy(self.patches[idx].astype(np.float32))
        proportions = torch.from_numpy(self.proportions[idx].astype(np.float32))

        # Normalizar si los valores son > 1 (Sentinel-2 SR)
        if patch.max() > 1.0:
            patch = patch / 10000.0  # Sentinel-2 SR scale factor

        # Normalizar con media/std
        if self.normalize:
            patch = (patch - self.mean) / self.std

        # Aplicar transformación
        if self.transform is not None:
            patch = self.transform(patch)

        # Para formato NPY, cada sample es 1 patch = 1 bag
        # Expandir a (1, C, H, W) y crear máscara
        patch = patch.unsqueeze(0)  # (1, C, H, W)

        # Padding a max_instances
        if self.max_instances > 1:
            padding = torch.zeros(
                self.max_instances - 1,
                patch.shape[1],
                patch.shape[2],
                patch.shape[3]
            )
            patch = torch.cat([patch, padding], dim=0)

        mask = torch.zeros(self.max_instances, dtype=torch.bool)
        mask[0] = True  # Solo el primer patch es válido

        return patch, proportions, mask

    def _getitem_npz(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Carga un bag del formato NPZ (múltiples patches por bag)."""
        bag_id = self.bag_ids[idx]
        bag_path = self.data_dir / "bags" / f"{bag_id}.npz"

        data = np.load(bag_path)
        patches = data['patches']
        proportions = data['proportions']

        # Asegurar formato (N, C, H, W)
        if patches.shape[-1] in [3, 4, 6]:
            patches = np.transpose(patches, (0, 3, 1, 2))

        patches = torch.from_numpy(patches.astype(np.float32))
        if patches.max() > 1.0:
            patches = patches / 255.0

        if self.normalize:
            patches = (patches - self.mean) / self.std

        if self.transform is not None:
            patches = torch.stack([self.transform(p) for p in patches])

        num_instances = patches.shape[0]

        if num_instances > self.max_instances:
            indices = torch.randperm(num_instances)[:self.max_instances]
            patches = patches[indices]
            num_instances = self.max_instances

        mask = torch.zeros(self.max_instances, dtype=torch.bool)
        mask[:num_instances] = True

        if num_instances < self.max_instances:
            padding_size = self.max_instances - num_instances
            padding = torch.zeros(
                padding_size,
                patches.shape[1],
                patches.shape[2],
                patches.shape[3]
            )
            patches = torch.cat([patches, padding], dim=0)

        proportions = torch.from_numpy(proportions.astype(np.float32))

        return patches, proportions, mask


class BagCollator:
    """
    Collator personalizado para batches de bags.
    
    Maneja bags de tamaño variable usando padding y máscaras.
    """
    
    def __init__(self, max_instances: int = 64):
        self.max_instances = max_instances
    
    def __call__(
        self, 
        batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            batch: Lista de tuplas (patches, proportions, mask)
        
        Returns:
            patches: (batch_size, max_instances, C, H, W)
            proportions: (batch_size, num_classes)
            masks: (batch_size, max_instances)
        """
        patches, proportions, masks = zip(*batch)
        
        patches = torch.stack(patches)
        proportions = torch.stack(proportions)
        masks = torch.stack(masks)
        
        return patches, proportions, masks


# ============================================================================
# Dataset sintético para testing
# ============================================================================

class SyntheticSpectralDataset(Dataset):
    """
    Dataset sintético para testing y debugging.
    
    Genera bags con patrones visuales simples que corresponden
    a diferentes clases (colores sólidos o patrones).
    """
    
    def __init__(
        self,
        num_samples: int = 1000,
        num_classes: int = 4,
        min_instances: int = 16,
        max_instances: int = 64,
        patch_size: int = 32,
        channels: int = 4,
        seed: int = 42
    ):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.min_instances = min_instances
        self.max_instances = max_instances
        self.patch_size = patch_size
        self.channels = channels
        
        np.random.seed(seed)
        
        # Generar datos sintéticos
        self.bags = []
        self.proportions = []
        
        # Colores/patrones base por clase
        self.class_colors = [
            [0.2, 0.6, 0.2, 0.8],  # Vegetación: verde
            [0.6, 0.4, 0.2, 0.5],  # Suelo: marrón
            [0.1, 0.2, 0.7, 0.3],  # Agua: azul
            [0.5, 0.5, 0.5, 0.4],  # Urbano: gris
        ]
        
        for _ in range(num_samples):
            # Generar proporciones aleatorias
            props = np.random.dirichlet(np.ones(num_classes))
            
            # Número de instancias
            n_instances = np.random.randint(min_instances, max_instances + 1)
            
            # Asignar clases a instancias según proporciones
            class_counts = np.round(props * n_instances).astype(int)
            # Ajustar para que sume exactamente n_instances
            diff = n_instances - class_counts.sum()
            class_counts[np.argmax(class_counts)] += diff
            
            # Generar patches
            patches = []
            for c in range(num_classes):
                for _ in range(class_counts[c]):
                    patch = self._generate_patch(c)
                    patches.append(patch)
            
            # Mezclar para que no estén ordenados por clase
            np.random.shuffle(patches)
            
            self.bags.append(np.array(patches))
            # Recalcular proporciones exactas
            self.proportions.append(class_counts / n_instances)
    
    def _generate_patch(self, class_id: int) -> np.ndarray:
        """Genera un patch sintético para una clase."""
        color = np.array(self.class_colors[class_id])
        
        # Base: color sólido con ruido
        patch = np.ones((self.channels, self.patch_size, self.patch_size)) * color.reshape(-1, 1, 1)
        
        # Añadir ruido
        noise = np.random.randn(self.channels, self.patch_size, self.patch_size) * 0.1
        patch = np.clip(patch + noise, 0, 1)
        
        # Añadir textura según clase
        if class_id == 0:  # Vegetación: textura granular
            texture = np.random.rand(self.channels, self.patch_size, self.patch_size) * 0.15
            patch = np.clip(patch + texture, 0, 1)
        elif class_id == 2:  # Agua: gradiente suave
            gradient = np.linspace(0, 0.2, self.patch_size).reshape(1, 1, -1)
            patch = np.clip(patch + gradient, 0, 1)
        elif class_id == 3:  # Urbano: líneas
            for i in range(0, self.patch_size, 8):
                patch[:, i:i+2, :] *= 0.8
        
        return patch.astype(np.float32)
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        patches = torch.from_numpy(self.bags[idx])
        proportions = torch.from_numpy(self.proportions[idx].astype(np.float32))
        
        # Padding
        num_instances = patches.shape[0]
        mask = torch.zeros(self.max_instances, dtype=torch.bool)
        mask[:num_instances] = True
        
        if num_instances < self.max_instances:
            padding = torch.zeros(
                self.max_instances - num_instances,
                self.channels,
                self.patch_size,
                self.patch_size
            )
            patches = torch.cat([patches, padding], dim=0)
        elif num_instances > self.max_instances:
            patches = patches[:self.max_instances]
            mask[:] = True
        
        return patches, proportions, mask


# ============================================================================
# Funciones auxiliares
# ============================================================================

def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    max_instances: int = 64,
    **kwargs
) -> Dict[str, DataLoader]:
    """
    Crea DataLoaders para train, val y test.
    
    Returns:
        Dict con 'train', 'val', 'test' DataLoaders
    """
    collator = BagCollator(max_instances=max_instances)
    
    loaders = {}
    
    for split in ['train', 'val', 'test']:
        dataset = SpectralUnmixingDataset(
            data_dir=data_dir,
            split=split,
            max_instances=max_instances,
            **kwargs
        )
        
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == 'train'),
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=True,
            drop_last=(split == 'train')
        )
    
    return loaders


# ============================================================================
# Test
# ============================================================================

if __name__ == "__main__":
    print("Testing SyntheticSpectralDataset...")
    
    # Crear dataset sintético
    dataset = SyntheticSpectralDataset(
        num_samples=100,
        num_classes=4,
        min_instances=16,
        max_instances=32
    )
    
    # Probar __getitem__
    patches, proportions, mask = dataset[0]
    print(f"Patches shape: {patches.shape}")
    print(f"Proportions: {proportions}")
    print(f"Mask: {mask.sum()} valid instances")
    
    # Probar DataLoader
    loader = DataLoader(
        dataset,
        batch_size=8,
        collate_fn=BagCollator(max_instances=32)
    )
    
    for batch_patches, batch_props, batch_masks in loader:
        print(f"\nBatch shapes:")
        print(f"  Patches: {batch_patches.shape}")
        print(f"  Proportions: {batch_props.shape}")
        print(f"  Masks: {batch_masks.shape}")
        print(f"  Proportions sum: {batch_props.sum(dim=-1)}")
        break
    
    print("\nAll tests passed!")
