"""
Organizador de Tiles desde GEE - HACK Spectral Unmixing
========================================================

Organiza los tiles descargados de GEE en la estructura del proyecto
y los fusiona en mosaicos completos.

Uso:
    python download_tiles_from_gee.py --organize
    python download_tiles_from_gee.py --merge
    python download_tiles_from_gee.py --status
"""

import argparse
import shutil
import logging
from pathlib import Path
from typing import List, Dict
import re

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Rutas del proyecto
PROJECT_ROOT = Path(r"C:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig\hack_spectral_unmixing\hack_spectral_unmixing")

# Estructura de directorios
DIRS = {
    "sentinel2": PROJECT_ROOT / "data" / "raw" / "sentinel2",
    "nlcd": PROJECT_ROOT / "data" / "raw" / "nlcd",
    "tiles": PROJECT_ROOT / "data" / "raw" / "tiles",
}

# Carpeta de descargas de Windows
DOWNLOADS_FOLDER = Path.home() / "Downloads"

# Carpeta de GEE en Drive (si se sincroniza)
GEE_DRIVE_FOLDER = "HACK_SpectralUnmixing_Large"


def find_tile_files(source_dir: Path = None) -> Dict[str, List[Path]]:
    """
    Busca archivos de tiles en la carpeta de descargas.

    Returns:
        Dict con listas de archivos por tipo (sentinel2, nlcd)
    """
    if source_dir is None:
        source_dir = DOWNLOADS_FOLDER

    files = {
        "sentinel2": [],
        "nlcd": []
    }

    # Patrones de archivos
    patterns = {
        "sentinel2": r"sentinel2_tile_r\d+_c\d+\.tif",
        "nlcd": r"nlcd_tile_r\d+_c\d+\.tif"
    }

    logger.info(f"Buscando tiles en: {source_dir}")

    for file_path in source_dir.glob("*.tif"):
        filename = file_path.name

        for file_type, pattern in patterns.items():
            if re.match(pattern, filename):
                files[file_type].append(file_path)
                break

    # También buscar sin prefijo "tile_"
    for file_path in source_dir.glob("sentinel2_r*.tif"):
        files["sentinel2"].append(file_path)

    for file_path in source_dir.glob("nlcd_r*.tif"):
        files["nlcd"].append(file_path)

    logger.info(f"Encontrados: {len(files['sentinel2'])} Sentinel-2, {len(files['nlcd'])} NLCD")

    return files


def organize_tiles(source_dir: Path = None):
    """
    Organiza los tiles descargados en la estructura del proyecto.
    """
    # Crear directorios
    for dir_path in DIRS.values():
        dir_path.mkdir(parents=True, exist_ok=True)

    tiles_dir = DIRS["tiles"]
    (tiles_dir / "sentinel2").mkdir(exist_ok=True)
    (tiles_dir / "nlcd").mkdir(exist_ok=True)

    # Buscar archivos
    files = find_tile_files(source_dir)

    copied = {"sentinel2": 0, "nlcd": 0}

    # Copiar Sentinel-2 tiles
    for src_path in files["sentinel2"]:
        dst_path = tiles_dir / "sentinel2" / src_path.name
        if not dst_path.exists():
            shutil.copy2(src_path, dst_path)
            copied["sentinel2"] += 1
            logger.info(f"  Copiado: {src_path.name}")

    # Copiar NLCD tiles
    for src_path in files["nlcd"]:
        dst_path = tiles_dir / "nlcd" / src_path.name
        if not dst_path.exists():
            shutil.copy2(src_path, dst_path)
            copied["nlcd"] += 1
            logger.info(f"  Copiado: {src_path.name}")

    logger.info(f"\nOrganización completada:")
    logger.info(f"  Sentinel-2: {copied['sentinel2']} tiles copiados")
    logger.info(f"  NLCD: {copied['nlcd']} tiles copiados")
    logger.info(f"\nTiles guardados en: {tiles_dir}")


def merge_tiles():
    """
    Fusiona los tiles en mosaicos completos usando rasterio.
    """
    try:
        import rasterio
        from rasterio.merge import merge
        import numpy as np
    except ImportError:
        logger.error("rasterio no instalado. Ejecuta: pip install rasterio")
        return

    tiles_dir = DIRS["tiles"]

    for data_type in ["sentinel2", "nlcd"]:
        tile_dir = tiles_dir / data_type
        tile_files = sorted(tile_dir.glob("*.tif"))

        if not tile_files:
            logger.warning(f"No se encontraron tiles de {data_type}")
            continue

        logger.info(f"\nFusionando {len(tile_files)} tiles de {data_type}...")

        # Abrir todos los tiles
        src_files = [rasterio.open(f) for f in tile_files]

        # Fusionar
        mosaic, out_transform = merge(src_files)

        # Obtener metadata del primer archivo
        out_meta = src_files[0].meta.copy()
        out_meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_transform,
            "compress": "lzw"
        })

        # Guardar mosaico
        output_path = DIRS[data_type] / f"{data_type}_mosaic.tif"
        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(mosaic)

        # Cerrar archivos
        for src in src_files:
            src.close()

        # Estadísticas
        size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"  Mosaico guardado: {output_path}")
        logger.info(f"  Tamaño: {size_mb:.1f} MB")
        logger.info(f"  Shape: {mosaic.shape}")


def show_status():
    """Muestra el estado de los datos."""
    logger.info("=" * 60)
    logger.info("ESTADO DE TILES - HACK SPECTRAL UNMIXING")
    logger.info("=" * 60)

    tiles_dir = DIRS["tiles"]

    for data_type in ["sentinel2", "nlcd"]:
        tile_dir = tiles_dir / data_type
        if tile_dir.exists():
            tiles = list(tile_dir.glob("*.tif"))
            logger.info(f"\n{data_type.upper()} tiles: {len(tiles)}")
            for t in sorted(tiles)[:5]:
                size_mb = t.stat().st_size / (1024 * 1024)
                logger.info(f"  - {t.name} ({size_mb:.1f} MB)")
            if len(tiles) > 5:
                logger.info(f"  ... y {len(tiles) - 5} más")
        else:
            logger.info(f"\n{data_type.upper()} tiles: No encontrados")

    # Mosaicos
    logger.info("\nMOSAICOS:")
    for data_type in ["sentinel2", "nlcd"]:
        mosaic_path = DIRS[data_type] / f"{data_type}_mosaic.tif"
        if mosaic_path.exists():
            size_mb = mosaic_path.stat().st_size / (1024 * 1024)
            logger.info(f"  [OK] {data_type}_mosaic.tif ({size_mb:.1f} MB)")
        else:
            logger.info(f"  [--] {data_type}_mosaic.tif (no existe)")


def main():
    parser = argparse.ArgumentParser(description="Organizar tiles de GEE")
    parser.add_argument('--organize', action='store_true',
                        help='Organizar tiles desde carpeta de descargas')
    parser.add_argument('--merge', action='store_true',
                        help='Fusionar tiles en mosaicos')
    parser.add_argument('--status', action='store_true',
                        help='Mostrar estado de los datos')
    parser.add_argument('--source', type=str, default=None,
                        help='Carpeta fuente de los tiles')
    args = parser.parse_args()

    if args.status:
        show_status()
    elif args.organize:
        source = Path(args.source) if args.source else None
        organize_tiles(source)
    elif args.merge:
        merge_tiles()
    else:
        # Por defecto, mostrar estado
        show_status()
        print("\nUso:")
        print("  --organize : Organizar tiles descargados")
        print("  --merge    : Fusionar tiles en mosaicos")
        print("  --status   : Ver estado actual")


if __name__ == "__main__":
    main()
