"""
Preparación de Bags para DINOv2 + DeepSet
==========================================

Procesa tiles de GEE y crea bags con patches para entrenar DINOv2.

Estructura:
    Tile (40x44 km) → Patches (32x32 px = 320m) → Bags (con proporciones NLCD)

Para DINOv2:
    - Input: patch 32x32 px (6 bandas Sentinel-2)
    - Se redimensiona a 224x224 durante entrenamiento
    - Output: 768-dim feature vector

Uso:
    python prepare_bags_dinov2.py --organize    # Organizar tiles descargados
    python prepare_bags_dinov2.py --process     # Crear bags y patches
    python prepare_bags_dinov2.py --status      # Ver estado
"""

import argparse
import json
import shutil
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import re

import numpy as np
from tqdm import tqdm

try:
    import rasterio
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("ADVERTENCIA: rasterio no instalado. Ejecuta: pip install rasterio")

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

PROJECT_ROOT = Path(r"C:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig\hack_spectral_unmixing\hack_spectral_unmixing")

DIRS = {
    "downloads": Path.home() / "Downloads",
    "tiles_s2": PROJECT_ROOT / "data" / "raw" / "tiles" / "sentinel2",
    "tiles_nlcd": PROJECT_ROOT / "data" / "raw" / "tiles" / "nlcd",
    "processed": PROJECT_ROOT / "data" / "processed",
    "patches": PROJECT_ROOT / "data" / "processed" / "patches",
}

GEE_FOLDER = "HACK_SpectralUnmixing"


@dataclass
class ProcessingConfig:
    """Configuración para procesamiento."""
    patch_size: int = 32           # Tamaño de patch en píxeles (32x32 = 320m a 10m/px)
    num_classes: int = 4           # Vegetación, Suelo, Agua, Urbano
    min_valid_ratio: float = 0.9   # Mínimo 90% de píxeles válidos
    min_entropy: float = 0.1       # Entropía mínima (evitar patches uniformes)
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


def find_tiles(source_dir: Path = None) -> Dict[str, List[Path]]:
    """Busca tiles de GEE en la carpeta de descargas."""
    if source_dir is None:
        source_dir = DIRS["downloads"]

    tiles = {"s2": [], "nlcd": []}

    # Buscar en carpeta de descargas
    for f in source_dir.glob("*.tif"):
        name = f.name.lower()
        if name.startswith("s2_r") or name.startswith("sentinel2_r"):
            tiles["s2"].append(f)
        elif name.startswith("nlcd_r"):
            tiles["nlcd"].append(f)

    # También buscar en subcarpeta de GEE
    gee_dir = source_dir / GEE_FOLDER
    if gee_dir.exists():
        for f in gee_dir.glob("*.tif"):
            name = f.name.lower()
            if name.startswith("s2_") or name.startswith("sentinel"):
                tiles["s2"].append(f)
            elif name.startswith("nlcd_"):
                tiles["nlcd"].append(f)

    logger.info(f"Tiles encontrados: {len(tiles['s2'])} S2, {len(tiles['nlcd'])} NLCD")
    return tiles


def organize_tiles(source_dir: Path = None):
    """Organiza tiles descargados en estructura del proyecto."""
    # Crear directorios
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)

    # Buscar tiles
    tiles = find_tiles(source_dir)

    # Copiar S2
    for src in tiles["s2"]:
        # Extraer nombre del tile (rXXcYY)
        match = re.search(r'r\d+c\d+', src.name.lower())
        if match:
            tile_id = match.group()
            dst = DIRS["tiles_s2"] / f"s2_{tile_id}.tif"
            if not dst.exists():
                shutil.copy2(src, dst)
                logger.info(f"Copiado: {src.name} → {dst.name}")

    # Copiar NLCD
    for src in tiles["nlcd"]:
        match = re.search(r'r\d+c\d+', src.name.lower())
        if match:
            tile_id = match.group()
            dst = DIRS["tiles_nlcd"] / f"nlcd_{tile_id}.tif"
            if not dst.exists():
                shutil.copy2(src, dst)
                logger.info(f"Copiado: {src.name} → {dst.name}")

    logger.info("Organización completada")


def compute_entropy(proportions: np.ndarray, eps: float = 1e-10) -> float:
    """Calcula entropía normalizada."""
    p = proportions + eps
    p = p / p.sum()
    entropy = -np.sum(p * np.log(p))
    max_entropy = np.log(len(p))
    return entropy / max_entropy if max_entropy > 0 else 0


def process_tile_pair(
    s2_path: Path,
    nlcd_path: Path,
    config: ProcessingConfig
) -> List[Dict]:
    """
    Procesa un par de tiles (S2 + NLCD) y extrae patches.

    Returns:
        Lista de dicts con {patch, proportions, position}
    """
    samples = []

    with rasterio.open(s2_path) as s2_src, rasterio.open(nlcd_path) as nlcd_src:
        # Verificar que tienen el mismo tamaño
        if s2_src.shape != nlcd_src.shape:
            logger.warning(f"Tamaños diferentes: S2={s2_src.shape}, NLCD={nlcd_src.shape}")
            # Usar el mínimo
            height = min(s2_src.height, nlcd_src.height)
            width = min(s2_src.width, nlcd_src.width)
        else:
            height, width = s2_src.height, s2_src.width

        # Calcular número de patches
        n_rows = height // config.patch_size
        n_cols = width // config.patch_size

        logger.info(f"  Tile: {width}x{height} px → {n_cols}x{n_rows} = {n_cols*n_rows} patches")

        for i in range(n_rows):
            for j in range(n_cols):
                # Window para este patch
                row_start = i * config.patch_size
                col_start = j * config.patch_size
                window = Window(col_start, row_start, config.patch_size, config.patch_size)

                # Leer S2
                s2_patch = s2_src.read(window=window)  # (C, H, W)

                # Verificar datos válidos
                valid_mask = ~np.isnan(s2_patch).any(axis=0) & (s2_patch.sum(axis=0) > 0)
                valid_ratio = valid_mask.sum() / (config.patch_size ** 2)

                if valid_ratio < config.min_valid_ratio:
                    continue

                # Leer NLCD
                nlcd_patch = nlcd_src.read(1, window=window)  # (H, W)

                # Calcular proporciones
                proportions = np.zeros(config.num_classes, dtype=np.float32)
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

                # Normalizar patch y reemplazar NaN con 0
                s2_patch = s2_patch.astype(np.float32)
                s2_patch = np.nan_to_num(s2_patch, nan=0.0, posinf=0.0, neginf=0.0)

                samples.append({
                    'patch': s2_patch,
                    'proportions': proportions,
                    'position': (i, j),
                    'entropy': entropy
                })

    return samples


def process_all_tiles(config: ProcessingConfig):
    """Procesa todos los tiles/mosaicos y crea el dataset."""
    if not HAS_RASTERIO:
        logger.error("rasterio no instalado")
        return

    # Buscar archivos S2 y NLCD
    s2_files = sorted(DIRS["tiles_s2"].glob("*.tif"))
    nlcd_files = sorted(DIRS["tiles_nlcd"].glob("*.tif"))

    if not s2_files:
        logger.error(f"No se encontraron archivos S2 en {DIRS['tiles_s2']}")
        return

    if not nlcd_files:
        logger.error(f"No se encontraron archivos NLCD en {DIRS['tiles_nlcd']}")
        return

    logger.info(f"Encontrados: {len(s2_files)} S2, {len(nlcd_files)} NLCD")

    all_samples = []

    # Caso 1: Mosaicos únicos (sin patrón rXXcYY)
    s2_mosaics = [f for f in s2_files if not re.search(r'r\d+c\d+', f.name)]
    nlcd_mosaics = [f for f in nlcd_files if not re.search(r'r\d+c\d+', f.name)]

    if s2_mosaics and nlcd_mosaics:
        # Usar primer mosaico de cada tipo
        s2_path = s2_mosaics[0]
        nlcd_path = nlcd_mosaics[0]
        logger.info(f"\nProcesando mosaicos:")
        logger.info(f"  S2: {s2_path.name}")
        logger.info(f"  NLCD: {nlcd_path.name}")
        samples = process_tile_pair(s2_path, nlcd_path, config)
        logger.info(f"  Patches extraídos: {len(samples)}")
        all_samples.extend(samples)

    # Caso 2: Tiles con patrón rXXcYY
    s2_tiles = [f for f in s2_files if re.search(r'r\d+c\d+', f.name)]
    nlcd_tiles = [f for f in nlcd_files if re.search(r'r\d+c\d+', f.name)]

    if s2_tiles and nlcd_tiles:
        s2_map = {re.search(r'r\d+c\d+', f.name).group(): f for f in s2_tiles}
        nlcd_map = {re.search(r'r\d+c\d+', f.name).group(): f for f in nlcd_tiles}
        common_tiles = set(s2_map.keys()) & set(nlcd_map.keys())
        logger.info(f"Tiles comunes: {len(common_tiles)}")

        for tile_id in tqdm(sorted(common_tiles), desc="Procesando tiles"):
            s2_path = s2_map[tile_id]
            nlcd_path = nlcd_map[tile_id]
            logger.info(f"\nProcesando tile {tile_id}")
            samples = process_tile_pair(s2_path, nlcd_path, config)
            logger.info(f"  Patches extraídos: {len(samples)}")
            all_samples.extend(samples)

    logger.info(f"\nTotal patches: {len(all_samples)}")

    if not all_samples:
        logger.error("No se extrajeron patches")
        return

    # Dividir en train/val/test
    np.random.seed(42)
    indices = np.random.permutation(len(all_samples))

    n_train = int(len(all_samples) * config.train_ratio)
    n_val = int(len(all_samples) * config.val_ratio)

    splits = {
        'train': indices[:n_train],
        'val': indices[n_train:n_train + n_val],
        'test': indices[n_train + n_val:]
    }

    # Crear directorio
    DIRS["patches"].mkdir(parents=True, exist_ok=True)

    # Guardar cada split
    for split_name, split_indices in splits.items():
        patches = np.stack([all_samples[i]['patch'] for i in split_indices])
        proportions = np.stack([all_samples[i]['proportions'] for i in split_indices])

        np.save(DIRS["patches"] / f"{split_name}_patches.npy", patches)
        np.save(DIRS["patches"] / f"{split_name}_proportions.npy", proportions)

        logger.info(f"{split_name}: {len(split_indices)} samples, shape={patches.shape}")

    # Guardar metadata
    metadata = {
        'num_samples': len(all_samples),
        'patch_size': config.patch_size,
        'num_classes': config.num_classes,
        'num_channels': all_samples[0]['patch'].shape[0],
        'class_names': ['Vegetacion', 'Suelo', 'Agua', 'Urbano'],
        'splits': {k: len(v) for k, v in splits.items()},
        'source': 'GEE mosaics'
    }

    with open(DIRS["processed"] / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"\nDataset guardado en: {DIRS['processed']}")

    # Estadísticas de proporciones
    all_props = np.stack([s['proportions'] for s in all_samples])
    logger.info("\nDistribución de clases (promedio):")
    for i, name in enumerate(['Vegetacion', 'Suelo', 'Agua', 'Urbano']):
        logger.info(f"  {name}: {all_props[:, i].mean():.3f} ± {all_props[:, i].std():.3f}")


def show_status():
    """Muestra estado actual."""
    logger.info("=" * 60)
    logger.info("ESTADO - HACK DINOv2 Dataset")
    logger.info("=" * 60)

    # Tiles
    for name, dir_path in [("Sentinel-2", DIRS["tiles_s2"]), ("NLCD", DIRS["tiles_nlcd"])]:
        if dir_path.exists():
            tiles = list(dir_path.glob("*.tif"))
            total_size = sum(f.stat().st_size for f in tiles) / (1024**3)
            logger.info(f"\n{name} tiles: {len(tiles)} ({total_size:.2f} GB)")
        else:
            logger.info(f"\n{name} tiles: No encontrados")

    # Dataset procesado
    patches_dir = DIRS["patches"]
    if patches_dir.exists():
        logger.info("\nDataset procesado:")
        for split in ['train', 'val', 'test']:
            p = patches_dir / f"{split}_patches.npy"
            if p.exists():
                data = np.load(p)
                size_mb = p.stat().st_size / (1024**2)
                logger.info(f"  {split}: {len(data)} samples, {size_mb:.1f} MB")
    else:
        logger.info("\nDataset procesado: No existe")

    # Metadata
    meta_path = DIRS["processed"] / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        logger.info(f"\nMetadata:")
        logger.info(f"  Total samples: {meta.get('num_samples', 'N/A')}")
        logger.info(f"  Patch size: {meta.get('patch_size', 'N/A')}")
        logger.info(f"  Channels: {meta.get('num_channels', 'N/A')}")


def main():
    parser = argparse.ArgumentParser(description="Preparar bags para DINOv2")
    parser.add_argument('--organize', action='store_true',
                        help='Organizar tiles descargados')
    parser.add_argument('--process', action='store_true',
                        help='Procesar tiles y crear dataset')
    parser.add_argument('--status', action='store_true',
                        help='Mostrar estado')
    parser.add_argument('--source', type=str, default=None,
                        help='Carpeta fuente de tiles')
    parser.add_argument('--patch-size', type=int, default=32,
                        help='Tamaño de patch (default: 32)')
    args = parser.parse_args()

    config = ProcessingConfig(patch_size=args.patch_size)

    if args.status:
        show_status()
    elif args.organize:
        source = Path(args.source) if args.source else None
        organize_tiles(source)
    elif args.process:
        process_all_tiles(config)
    else:
        show_status()
        print("\nUso:")
        print("  --organize : Organizar tiles desde descargas")
        print("  --process  : Crear dataset de patches")
        print("  --status   : Ver estado actual")


if __name__ == "__main__":
    main()
