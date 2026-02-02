#!/usr/bin/env python3
"""
Inferencia en Producción - Sistema HACK
========================================

Script para ejecutar inferencia en nuevas imágenes satelitales.

Uso:
    # Inferencia sobre imagen completa (genera mapa)
    python scripts/inference.py --checkpoint model.pt --image naip.tif --output map.tif
    
    # Inferencia sobre bags pre-procesados
    python scripts/inference.py --checkpoint model.pt --bags data/test/ --output predictions.npz
    
    # Clasificación per-instancia
    python scripts/inference.py --checkpoint model.pt --patches patches/ --output classifications.csv
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple, List
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Agregar path del proyecto
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.deepset import DeepSetModel
from utils.dataset import SpectralUnmixingDataset, BagCollator


# ============================================================================
# Dataset para Inferencia
# ============================================================================

class InferenceDataset(Dataset):
    """Dataset para inferencia sobre imagen completa."""
    
    def __init__(
        self,
        image_path: str,
        patch_size: int = 32,
        stride: int = 32,
        channels: List[int] = [0, 1, 2, 3]
    ):
        """
        Args:
            image_path: Ruta a imagen GeoTIFF
            patch_size: Tamaño del patch
            stride: Stride entre patches
            channels: Índices de canales a usar
        """
        try:
            import rasterio
        except ImportError:
            raise ImportError("rasterio required for image inference. Install with: pip install rasterio")
        
        self.patch_size = patch_size
        self.stride = stride
        self.channels = channels
        
        # Cargar imagen
        with rasterio.open(image_path) as src:
            self.image = src.read(channels).astype(np.float32)
            self.transform = src.transform
            self.crs = src.crs
            self.profile = src.profile
        
        # Normalizar
        for i in range(len(channels)):
            ch = self.image[i]
            if ch.max() > 1:
                self.image[i] = ch / 255.0
        
        _, self.height, self.width = self.image.shape
        
        # Calcular posiciones de patches
        self.positions = []
        for y in range(0, self.height - patch_size + 1, stride):
            for x in range(0, self.width - patch_size + 1, stride):
                self.positions.append((y, x))
        
        print(f"Image loaded: {self.width}x{self.height}, {len(self.positions)} patches")
    
    def __len__(self):
        return len(self.positions)
    
    def __getitem__(self, idx):
        y, x = self.positions[idx]
        patch = self.image[:, y:y+self.patch_size, x:x+self.patch_size]
        return torch.from_numpy(patch), (y, x)


class PatchFolderDataset(Dataset):
    """Dataset para carpeta con imágenes de patches."""
    
    def __init__(self, folder_path: str, extensions: List[str] = ['.png', '.jpg', '.tif']):
        self.folder = Path(folder_path)
        self.files = []
        
        for ext in extensions:
            self.files.extend(self.folder.glob(f'*{ext}'))
        
        self.files = sorted(self.files)
        print(f"Found {len(self.files)} patch files")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        import cv2
        
        path = self.files[idx]
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        
        if img is None:
            raise ValueError(f"Could not load: {path}")
        
        # Convertir a formato esperado
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        
        # BGR to RGB si es necesario
        if img.shape[-1] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Agregar canal IR sintético
            ir = (img[:,:,0] * 0.5 + img[:,:,1] * 0.3).astype(img.dtype)
            img = np.concatenate([img, ir[:,:,np.newaxis]], axis=-1)
        
        # HWC -> CHW y normalizar
        img = img.transpose(2, 0, 1).astype(np.float32)
        if img.max() > 1:
            img = img / 255.0
        
        return torch.from_numpy(img), path.stem


# ============================================================================
# Funciones de Inferencia
# ============================================================================

def load_model(checkpoint_path: str, device: torch.device) -> Tuple[DeepSetModel, dict]:
    """Carga modelo desde checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extraer configuración
    config = checkpoint.get('config', {})
    model_config = config.get('model', {
        'backbone': 'resnet18',
        'input_channels': 4,
        'feature_dim': 512,
        'hidden_dims': [256, 128],
        'num_classes': 4,
        'aggregation': 'mean'
    })
    
    # Crear modelo
    model = DeepSetModel(
        backbone=model_config.get('backbone', 'resnet18'),
        pretrained=False,
        input_channels=model_config.get('input_channels', 4),
        feature_dim=model_config.get('feature_dim', 512),
        hidden_dims=model_config.get('hidden_dims', [256, 128]),
        num_classes=model_config.get('num_classes', 4),
        aggregation=model_config.get('aggregation', 'mean')
    )
    
    # Cargar pesos
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, config


def predict_bags(
    model: DeepSetModel,
    data_dir: str,
    device: torch.device,
    batch_size: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predice proporciones para bags pre-procesados.
    
    Returns:
        predictions: (n_bags, n_classes)
        targets: (n_bags, n_classes) o None si no hay targets
    """
    dataset = SpectralUnmixingDataset(data_dir, split=None)
    collator = BagCollator(max_instances=64)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting bags"):
            patches, props, masks = batch
            patches = patches.to(device)
            masks = masks.to(device)
            
            pred = model(patches, masks)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(props.numpy())
    
    return np.vstack(all_preds), np.vstack(all_targets)


def predict_image(
    model: DeepSetModel,
    image_path: str,
    device: torch.device,
    patch_size: int = 32,
    stride: int = 32,
    batch_size: int = 64
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Genera mapa de proporciones para imagen completa.
    
    Returns:
        predictions: (H, W, n_classes) mapa de proporciones
        per_instance: (H, W) mapa de clase mayoritaria
        metadata: diccionario con transform, crs, etc.
    """
    dataset = InferenceDataset(image_path, patch_size, stride)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Inicializar mapas
    n_classes = model.num_classes
    out_h = (dataset.height - patch_size) // stride + 1
    out_w = (dataset.width - patch_size) // stride + 1
    
    prop_map = np.zeros((out_h, out_w, n_classes), dtype=np.float32)
    
    with torch.no_grad():
        for patches, positions in tqdm(loader, desc="Processing image"):
            patches = patches.to(device)
            
            # Predicción per-instancia
            preds = model.predict_instance(patches)
            preds = preds.cpu().numpy()
            
            # Llenar mapa
            for pred, (y, x) in zip(preds, positions):
                gy, gx = y // stride, x // stride
                prop_map[gy, gx] = pred
    
    # Mapa de clase dominante
    class_map = np.argmax(prop_map, axis=-1)
    
    metadata = {
        'transform': dataset.transform,
        'crs': str(dataset.crs),
        'patch_size': patch_size,
        'stride': stride,
        'original_size': (dataset.height, dataset.width)
    }
    
    return prop_map, class_map, metadata


def predict_patches(
    model: DeepSetModel,
    patches_dir: str,
    device: torch.device,
    batch_size: int = 32
) -> List[dict]:
    """
    Clasifica patches individuales.
    
    Returns:
        Lista de diccionarios con nombre y predicción
    """
    dataset = PatchFolderDataset(patches_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    results = []
    
    with torch.no_grad():
        for patches, names in tqdm(loader, desc="Classifying patches"):
            patches = patches.to(device)
            preds = model.predict_instance(patches)
            preds = preds.cpu().numpy()
            
            for name, pred in zip(names, preds):
                results.append({
                    'name': name,
                    'class': int(np.argmax(pred)),
                    'confidence': float(pred.max()),
                    'probabilities': pred.tolist()
                })
    
    return results


def save_geotiff(
    array: np.ndarray,
    output_path: str,
    transform,
    crs: str
):
    """Guarda array como GeoTIFF."""
    import rasterio
    from rasterio.transform import from_bounds
    
    if array.ndim == 2:
        count = 1
        array = array[np.newaxis, :, :]
    else:
        # (H, W, C) -> (C, H, W)
        array = array.transpose(2, 0, 1)
        count = array.shape[0]
    
    profile = {
        'driver': 'GTiff',
        'dtype': array.dtype,
        'width': array.shape[2],
        'height': array.shape[1],
        'count': count,
        'crs': crs,
        'transform': transform
    }
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(array)
    
    print(f"Saved: {output_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='HACK System Inference')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path')
    
    # Modos de entrada
    parser.add_argument('--image', type=str, default=None,
                        help='Path to input GeoTIFF image')
    parser.add_argument('--bags', type=str, default=None,
                        help='Path to directory with bag .npz files')
    parser.add_argument('--patches', type=str, default=None,
                        help='Path to directory with patch images')
    
    # Parámetros
    parser.add_argument('--patch-size', type=int, default=32,
                        help='Patch size (default: 32)')
    parser.add_argument('--stride', type=int, default=32,
                        help='Stride for image inference (default: 32)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cuda, mps, cpu')
    
    args = parser.parse_args()
    
    # Verificar que se especificó un modo
    if not any([args.image, args.bags, args.patches]):
        parser.error("Must specify one of: --image, --bags, --patches")
    
    # Device
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Cargar modelo
    print(f"Loading model: {args.checkpoint}")
    model, config = load_model(args.checkpoint, device)
    
    class_names = config.get('classes', {}).get('names', 
                   ['Vegetation', 'Soil', 'Water', 'Urban'])
    
    # Ejecutar inferencia según modo
    if args.image:
        # Inferencia sobre imagen completa
        print(f"\nProcessing image: {args.image}")
        
        prop_map, class_map, metadata = predict_image(
            model, args.image, device,
            args.patch_size, args.stride, args.batch_size
        )
        
        # Guardar resultados
        output_path = Path(args.output)
        
        # Mapa de proporciones
        np.savez_compressed(
            str(output_path.with_suffix('.npz')),
            proportions=prop_map,
            classes=class_map,
            class_names=class_names,
            **metadata
        )
        
        # GeoTIFF con clase dominante
        if output_path.suffix in ['.tif', '.tiff']:
            save_geotiff(class_map.astype(np.uint8), str(output_path),
                        metadata['transform'], metadata['crs'])
        
        print(f"\nResults saved to: {output_path}")
        
    elif args.bags:
        # Inferencia sobre bags pre-procesados
        print(f"\nProcessing bags from: {args.bags}")
        
        predictions, targets = predict_bags(model, args.bags, device, args.batch_size)
        
        # Guardar predicciones
        np.savez_compressed(
            args.output,
            predictions=predictions,
            targets=targets,
            class_names=class_names
        )
        
        # Métricas
        from utils.metrics import compute_r2, compute_rmse
        
        r2 = compute_r2(predictions, targets)
        rmse = compute_rmse(predictions, targets)
        
        print(f"\nResults:")
        print(f"  R²: {r2:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"\nSaved to: {args.output}")
        
    else:  # args.patches
        # Clasificación per-instancia
        print(f"\nClassifying patches from: {args.patches}")
        
        results = predict_patches(model, args.patches, device, args.batch_size)
        
        # Guardar como CSV
        if args.output.endswith('.csv'):
            import csv
            with open(args.output, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['name', 'class', 'class_name', 'confidence'] + 
                               [f'prob_{c}' for c in class_names])
                for r in results:
                    writer.writerow([
                        r['name'],
                        r['class'],
                        class_names[r['class']],
                        r['confidence']
                    ] + r['probabilities'])
        else:
            # Guardar como JSON
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
        
        print(f"\nClassified {len(results)} patches")
        print(f"Results saved to: {args.output}")
        
        # Resumen
        from collections import Counter
        class_counts = Counter(r['class'] for r in results)
        print("\nClass distribution:")
        for cls_idx, count in sorted(class_counts.items()):
            print(f"  {class_names[cls_idx]}: {count} ({count/len(results)*100:.1f}%)")


if __name__ == '__main__':
    main()
