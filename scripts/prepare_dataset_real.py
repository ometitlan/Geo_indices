"""
Preparación de Dataset REAL - HACK Spectral Unmixing
=====================================================

Usa Sentinel-2 (entrada) + NLCD (etiquetas) para crear bags de entrenamiento.
Ambos cubren el AOI completo y están en la misma proyección (EPSG:32610).

Uso:
    python scripts/prepare_dataset_real.py
"""

import argparse
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

try:
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("ADVERTENCIA: rasterio no instalado. Ejecuta: pip install rasterio")


@dataclass
class Config:
    """Configuración para preprocesamiento."""
    patch_size: int = 32          # Tamaño de patch en píxeles Sentinel (32x32 = 320m x 320m)
    num_classes: int = 4          # Vegetación, Suelo, Agua, Urbano
    min_valid_ratio: float = 0.8  # Mínimo 80% de píxeles válidos en el patch
    min_entropy: float = 0.2      # Entropía mínima para incluir el bag
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


def compute_entropy(proportions: np.ndarray, eps: float = 1e-10) -> float:
    """Calcula entropía de Shannon normalizada."""
    p = proportions + eps
    p = p / p.sum()
    entropy = -np.sum(p * np.log(p))
    max_entropy = np.log(len(proportions))
    return entropy / max_entropy if max_entropy > 0 else 0


def align_nlcd_to_sentinel(
    nlcd_path: str,
    sentinel_path: str,
    output_path: str
) -> str:
    """
    Reproyecta y alinea NLCD a la grilla de Sentinel-2.
    """
    with rasterio.open(sentinel_path) as s2_src:
        s2_crs = s2_src.crs
        s2_transform = s2_src.transform
        s2_width = s2_src.width
        s2_height = s2_src.height

    with rasterio.open(nlcd_path) as nlcd_src:
        nlcd_data = nlcd_src.read(1)
        nlcd_crs = nlcd_src.crs
        nlcd_transform = nlcd_src.transform

        # Crear array de destino
        nlcd_aligned = np.zeros((s2_height, s2_width), dtype=np.uint8)

        # Reproyectar
        reproject(
            source=nlcd_data,
            destination=nlcd_aligned,
            src_transform=nlcd_transform,
            src_crs=nlcd_crs,
            dst_transform=s2_transform,
            dst_crs=s2_crs,
            resampling=Resampling.nearest
        )

    # Guardar
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(
        output_path, 'w',
        driver='GTiff',
        height=s2_height,
        width=s2_width,
        count=1,
        dtype=np.uint8,
        crs=s2_crs,
        transform=s2_transform
    ) as dst:
        dst.write(nlcd_aligned, 1)

    print(f"NLCD alineado guardado en: {output_path}")
    return str(output_path)


def extract_patches_and_proportions(
    sentinel_data: np.ndarray,
    nlcd_data: np.ndarray,
    config: Config
) -> List[Dict]:
    """
    Extrae patches de Sentinel-2 y calcula proporciones desde NLCD.

    Args:
        sentinel_data: Array (C, H, W) con bandas Sentinel-2
        nlcd_data: Array (H, W) con clases 0-3
        config: Configuración

    Returns:
        Lista de bags con patches y proporciones
    """
    C, H, W = sentinel_data.shape
    patch_size = config.patch_size

    # Número de patches en cada dimensión
    n_rows = H // patch_size
    n_cols = W // patch_size

    print(f"Imagen: {H}x{W} píxeles")
    print(f"Patches de {patch_size}x{patch_size} = {n_rows}x{n_cols} = {n_rows * n_cols} patches potenciales")

    bags = []

    for i in tqdm(range(n_rows), desc="Extrayendo patches"):
        for j in range(n_cols):
            r_start = i * patch_size
            r_end = r_start + patch_size
            c_start = j * patch_size
            c_end = c_start + patch_size

            # Extraer patch de Sentinel-2
            patch = sentinel_data[:, r_start:r_end, c_start:c_end]

            # Extraer región de NLCD
            nlcd_patch = nlcd_data[r_start:r_end, c_start:c_end]

            # Verificar datos válidos (no NaN, no 0 en todas las bandas)
            valid_mask = ~np.isnan(patch).any(axis=0) & (patch.sum(axis=0) > 0)
            valid_ratio = valid_mask.sum() / (patch_size * patch_size)

            if valid_ratio < config.min_valid_ratio:
                continue

            # Verificar NLCD válido (clases 0-3)
            nlcd_valid = (nlcd_patch >= 0) & (nlcd_patch <= 3)
            nlcd_valid_ratio = nlcd_valid.sum() / (patch_size * patch_size)

            if nlcd_valid_ratio < config.min_valid_ratio:
                continue

            # Calcular proporciones
            proportions = np.zeros(config.num_classes)
            for c in range(config.num_classes):
                proportions[c] = (nlcd_patch == c).sum()

            total = proportions.sum()
            if total > 0:
                proportions = proportions / total
            else:
                continue

            # Filtrar por entropía
            entropy = compute_entropy(proportions)
            if entropy < config.min_entropy:
                continue

            # Normalizar patch (0-1)
            patch_normalized = patch.astype(np.float32)
            for b in range(C):
                band = patch_normalized[b]
                if band.max() > 1:  # Si no está normalizado
                    patch_normalized[b] = band / 10000.0  # Sentinel-2 SR scale

            bags.append({
                'patch': patch_normalized,
                'proportions': proportions.astype(np.float32),
                'position': (i, j),
                'entropy': entropy
            })

    return bags


def save_dataset(
    bags: List[Dict],
    output_dir: Path,
    config: Config
):
    """Guarda el dataset en formato NumPy."""

    if len(bags) == 0:
        print("ERROR: No se generaron bags!")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "patches").mkdir(exist_ok=True)
    (output_dir / "splits").mkdir(exist_ok=True)

    # Mezclar y dividir
    np.random.seed(42)
    indices = np.random.permutation(len(bags))

    n_train = int(len(bags) * config.train_ratio)
    n_val = int(len(bags) * config.val_ratio)

    splits = {
        'train': indices[:n_train],
        'val': indices[n_train:n_train + n_val],
        'test': indices[n_train + n_val:]
    }

    # Guardar cada split
    for split_name, split_indices in splits.items():
        patches = []
        proportions = []

        for idx in split_indices:
            patches.append(bags[idx]['patch'])
            proportions.append(bags[idx]['proportions'])

        if len(patches) > 0:
            patches = np.stack(patches)
            proportions = np.stack(proportions)

            np.save(output_dir / "patches" / f"{split_name}_patches.npy", patches)
            np.save(output_dir / "patches" / f"{split_name}_proportions.npy", proportions)

        # Guardar lista de IDs
        with open(output_dir / "splits" / f"{split_name}.txt", 'w') as f:
            f.write('\n'.join([f"bag_{i:05d}" for i in split_indices]))

        print(f"{split_name}: {len(split_indices)} bags")

    # Guardar metadatos
    metadata = {
        'num_bags': len(bags),
        'patch_size': config.patch_size,
        'num_classes': config.num_classes,
        'class_names': ['Vegetacion', 'Suelo', 'Agua', 'Urbano'],
        'splits': {k: len(v) for k, v in splits.items()}
    }

    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDataset guardado en: {output_dir}")
    print(f"Total bags: {len(bags)}")


def main():
    parser = argparse.ArgumentParser(description="Preparar dataset HACK desde datos reales")
    parser.add_argument('--patch-size', type=int, default=32, help='Tamaño de patch')
    parser.add_argument('--min-entropy', type=float, default=0.2, help='Entropía mínima')
    args = parser.parse_args()

    if not HAS_RASTERIO:
        print("ERROR: Instala rasterio primero: pip install rasterio")
        return

    # Rutas
    PROJECT_ROOT = Path(r"C:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig\hack_spectral_unmixing\hack_spectral_unmixing")

    sentinel_path = PROJECT_ROOT / "data" / "raw" / "sentinel2" / "sentinel2_mosaic.tif"
    nlcd_path = PROJECT_ROOT / "data" / "raw" / "nlcd" / "nlcd_4classes.tif"
    nlcd_aligned_path = PROJECT_ROOT / "data" / "processed" / "nlcd_aligned.tif"
    output_dir = PROJECT_ROOT / "data" / "processed"

    # Verificar archivos
    print("=" * 60)
    print("PREPARACIÓN DE DATASET - HACK SPECTRAL UNMIXING")
    print("=" * 60)

    if not sentinel_path.exists():
        print(f"ERROR: No se encontró Sentinel-2 en {sentinel_path}")
        return

    if not nlcd_path.exists():
        print(f"ERROR: No se encontró NLCD en {nlcd_path}")
        return

    print(f"\nSentinel-2: {sentinel_path}")
    print(f"NLCD: {nlcd_path}")

    # Configuración
    config = Config(
        patch_size=args.patch_size,
        min_entropy=args.min_entropy
    )

    # Paso 1: Alinear NLCD a Sentinel-2
    print("\n" + "-" * 60)
    print("Paso 1: Alineando NLCD a grilla Sentinel-2...")
    print("-" * 60)

    nlcd_aligned_path = align_nlcd_to_sentinel(
        str(nlcd_path),
        str(sentinel_path),
        str(nlcd_aligned_path)
    )

    # Paso 2: Cargar datos
    print("\n" + "-" * 60)
    print("Paso 2: Cargando datos...")
    print("-" * 60)

    with rasterio.open(sentinel_path) as src:
        sentinel_data = src.read()  # (C, H, W)
        print(f"Sentinel-2: {sentinel_data.shape} (bandas, alto, ancho)")

    with rasterio.open(nlcd_aligned_path) as src:
        nlcd_data = src.read(1)  # (H, W)
        print(f"NLCD alineado: {nlcd_data.shape}")

    # Paso 3: Extraer patches
    print("\n" + "-" * 60)
    print("Paso 3: Extrayendo patches y proporciones...")
    print("-" * 60)

    bags = extract_patches_and_proportions(sentinel_data, nlcd_data, config)

    # Paso 4: Guardar dataset
    print("\n" + "-" * 60)
    print("Paso 4: Guardando dataset...")
    print("-" * 60)

    save_dataset(bags, output_dir, config)

    print("\n" + "=" * 60)
    print("COMPLETADO")
    print("=" * 60)
    print(f"\nSiguiente paso:")
    print(f"  python scripts/train.py")


if __name__ == "__main__":
    main()
