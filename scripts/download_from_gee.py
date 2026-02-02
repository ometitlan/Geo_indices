#!/usr/bin/env python3
"""
DOWNLOAD_FROM_GEE.PY - Descargar y organizar datos de Google Earth Engine
==========================================================================

Este script organiza los GeoTIFFs exportados desde GEE en la estructura
correcta del proyecto.

Estructura de destino:
    hack_spectral_unmixing/
    └── data/
        ├── raw/
        │   ├── sentinel2/
        │   │   └── sentinel2_mosaic.tif
        │   ├── naip/
        │   │   └── naip_subregion.tif
        │   ├── nlcd/
        │   │   └── nlcd_4classes.tif
        │   └── gee_exports/
        │       ├── classification_rf.tif
        │       └── training_samples.csv
        └── processed/
            └── (datos procesados)

Uso:
    python scripts/download_from_gee.py --setup      # Crear estructura
    python scripts/download_from_gee.py --organize   # Organizar archivos descargados
    python scripts/download_from_gee.py --status     # Ver estado
"""

import os
import sys
import argparse
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional

# ============================================================================
# CONFIGURACION - RUTAS DEL PROYECTO
# ============================================================================

# Ruta base del proyecto
PROJECT_ROOT = Path(r"C:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig\hack_spectral_unmixing\hack_spectral_unmixing")

# Estructura de directorios
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Subdirectorios para cada fuente
DIRS = {
    "sentinel2": RAW_DIR / "sentinel2",
    "naip": RAW_DIR / "naip",
    "nlcd": RAW_DIR / "nlcd",
    "gee_exports": RAW_DIR / "gee_exports",
    "processed": PROCESSED_DIR,
    "aligned": PROCESSED_DIR / "aligned",
}

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# ARCHIVOS ESPERADOS DE GEE
# ============================================================================

# Archivos que se exportan desde GEE y dónde deben ir
GEE_FILES = {
    "sentinel2_mosaic.tif": {
        "description": "Mosaico Sentinel-2 (B2,B3,B4,B8,NDVI,NDWI)",
        "destination": DIRS["sentinel2"] / "sentinel2_mosaic.tif",
        "required": True,
    },
    "nlcd_4classes.tif": {
        "description": "NLCD remapeado a 4 clases HACK",
        "destination": DIRS["nlcd"] / "nlcd_4classes.tif",
        "required": True,
    },
    "naip_subregion.tif": {
        "description": "NAIP subregión alta resolución (1m)",
        "destination": DIRS["naip"] / "naip_subregion.tif",
        "required": True,
    },
    "classification_rf.tif": {
        "description": "Clasificación Random Forest (resultado GEE)",
        "destination": DIRS["gee_exports"] / "classification_rf.tif",
        "required": False,
    },
    "training_samples.csv": {
        "description": "Muestras de entrenamiento extraídas",
        "destination": DIRS["gee_exports"] / "training_samples.csv",
        "required": False,
    },
}


# ============================================================================
# FUNCIONES
# ============================================================================

def setup_directories() -> None:
    """Crear estructura de directorios del proyecto."""
    logger.info("=" * 60)
    logger.info("CREANDO ESTRUCTURA DE DIRECTORIOS")
    logger.info("=" * 60)
    logger.info(f"Proyecto: {PROJECT_ROOT}")
    logger.info("")

    for name, path in DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        relative = path.relative_to(PROJECT_ROOT)
        logger.info(f"  [OK] {relative}")

    logger.info("")
    logger.info("Estructura creada correctamente")


def check_status() -> Dict[str, dict]:
    """
    Verificar estado de los archivos.

    Returns:
        Dict con estado de cada archivo
    """
    status = {}

    for filename, info in GEE_FILES.items():
        dest_path = info["destination"]
        exists = dest_path.exists()
        size_mb = dest_path.stat().st_size / (1024**2) if exists else 0

        status[filename] = {
            "exists": exists,
            "size_mb": size_mb,
            "path": dest_path,
            "description": info["description"],
            "required": info["required"],
        }

    return status


def print_status() -> None:
    """Imprimir estado de los archivos."""
    logger.info("=" * 60)
    logger.info("ESTADO DE DATOS - HACK SPECTRAL UNMIXING")
    logger.info("=" * 60)
    logger.info(f"Proyecto: {PROJECT_ROOT}")
    logger.info("")

    status = check_status()

    required_ok = 0
    required_total = 0

    logger.info("ARCHIVOS REQUERIDOS:")
    for filename, info in status.items():
        if info["required"]:
            required_total += 1
            icon = "[OK]" if info["exists"] else "[--]"
            size = f"{info['size_mb']:.1f} MB" if info["exists"] else "No encontrado"
            logger.info(f"  {icon} {filename:30} {size}")
            if info["exists"]:
                required_ok += 1

    logger.info("")
    logger.info("ARCHIVOS OPCIONALES:")
    for filename, info in status.items():
        if not info["required"]:
            icon = "[OK]" if info["exists"] else "[--]"
            size = f"{info['size_mb']:.1f} MB" if info["exists"] else "No descargado"
            logger.info(f"  {icon} {filename:30} {size}")

    logger.info("")
    logger.info("-" * 60)
    logger.info(f"Requeridos: {required_ok}/{required_total}")

    if required_ok == required_total:
        logger.info("")
        logger.info("DATOS LISTOS - Siguiente paso:")
        logger.info("  python scripts/prepare_dataset.py")
    else:
        logger.info("")
        logger.info("FALTAN DATOS - Ver instrucciones abajo")


def find_downloads(search_dirs: List[Path]) -> Dict[str, Path]:
    """
    Buscar archivos descargados en directorios comunes.

    Args:
        search_dirs: Lista de directorios donde buscar

    Returns:
        Dict con archivos encontrados
    """
    found = {}

    for search_dir in search_dirs:
        if not search_dir.exists():
            continue

        for filename in GEE_FILES.keys():
            file_path = search_dir / filename
            if file_path.exists() and filename not in found:
                found[filename] = file_path

    return found


def organize_files(source_dir: Optional[Path] = None) -> None:
    """
    Organizar archivos descargados en la estructura del proyecto.

    Args:
        source_dir: Directorio fuente (opcional)
    """
    logger.info("=" * 60)
    logger.info("ORGANIZANDO ARCHIVOS")
    logger.info("=" * 60)

    # Directorios donde buscar descargas
    search_dirs = [
        source_dir,
        Path.home() / "Downloads",
        Path.home() / "Descargas",
        PROJECT_ROOT / "downloads",
        DIRS["gee_exports"],
    ]
    search_dirs = [d for d in search_dirs if d is not None]

    logger.info("Buscando archivos en:")
    for d in search_dirs:
        if d.exists():
            logger.info(f"  {d}")
    logger.info("")

    # Buscar archivos
    found = find_downloads(search_dirs)

    if not found:
        logger.warning("No se encontraron archivos para organizar")
        print_instructions()
        return

    # Copiar archivos a destinos
    organized = 0
    for filename, src_path in found.items():
        dest_path = GEE_FILES[filename]["destination"]

        # Crear directorio destino si no existe
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        if src_path != dest_path:
            shutil.copy2(src_path, dest_path)
            logger.info(f"  [OK] {filename}")
            logger.info(f"       -> {dest_path.relative_to(PROJECT_ROOT)}")
            organized += 1
        else:
            logger.info(f"  [==] {filename} (ya en destino)")

    logger.info("")
    logger.info(f"Archivos organizados: {organized}")

    # Verificar rasters
    verify_rasters()


def verify_rasters() -> None:
    """Verificar que los rasters sean válidos."""
    try:
        import rasterio
    except ImportError:
        logger.warning("rasterio no instalado - no se puede verificar")
        return

    logger.info("")
    logger.info("Verificando rasters:")

    raster_files = [
        DIRS["sentinel2"] / "sentinel2_mosaic.tif",
        DIRS["nlcd"] / "nlcd_4classes.tif",
        DIRS["naip"] / "naip_subregion.tif",
    ]

    for raster_path in raster_files:
        if raster_path.exists():
            try:
                with rasterio.open(raster_path) as src:
                    logger.info(f"  {raster_path.name}:")
                    logger.info(f"    Tamaño: {src.width} x {src.height} px")
                    logger.info(f"    Bandas: {src.count}")
                    logger.info(f"    CRS: {src.crs}")
                    logger.info(f"    Resolución: {abs(src.res[0]):.1f}m")
            except Exception as e:
                logger.error(f"  Error: {raster_path.name} - {e}")


def print_instructions() -> None:
    """Imprimir instrucciones detalladas."""
    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║          INSTRUCCIONES - DESCARGAR DATOS DE GOOGLE EARTH ENGINE      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  PASO 1: EJECUTAR SCRIPT EN GEE                                     ║
║  ─────────────────────────────────────────────────────────────────  ║
║  1. Abrir: https://code.earthengine.google.com/                     ║
║  2. Copiar contenido de: scripts/gee_classification.js              ║
║  3. Pegar en el editor y hacer clic en "Run"                        ║
║  4. Ir a pestaña "Tasks" (arriba a la derecha)                      ║
║  5. Hacer clic en "RUN" en cada tarea de exportación                ║
║                                                                      ║
║  PASO 2: ESPERAR EXPORTACIONES                                      ║
║  ─────────────────────────────────────────────────────────────────  ║
║  - Las tareas tardan 10-30 minutos                                  ║
║  - Estado "RUNNING" -> "COMPLETED"                                  ║
║                                                                      ║
║  PASO 3: DESCARGAR DE GOOGLE DRIVE                                  ║
║  ─────────────────────────────────────────────────────────────────  ║
║  1. Ir a: https://drive.google.com/                                 ║
║  2. Buscar carpeta: HACK_SpectralUnmixing                           ║
║  3. Descargar estos archivos:                                       ║
║     - sentinel2_mosaic.tif                                          ║
║     - nlcd_4classes.tif                                             ║
║     - naip_subregion.tif                                            ║
║     - classification_rf.tif (opcional)                              ║
║     - training_samples.csv (opcional)                               ║
║                                                                      ║
║  PASO 4: ORGANIZAR ARCHIVOS                                         ║
║  ─────────────────────────────────────────────────────────────────  ║
║  Opción A - Automático:                                             ║
║    Descargar a tu carpeta de Descargas, luego ejecutar:             ║
║    python scripts/download_from_gee.py --organize                   ║
║                                                                      ║
║  Opción B - Manual:                                                 ║
║    Copiar archivos directamente a:                                  ║
║    {s2}    ║
║    {nlcd}    ║
║    {naip}    ║
║                                                                      ║
║  PASO 5: VERIFICAR                                                  ║
║  ─────────────────────────────────────────────────────────────────  ║
║    python scripts/download_from_gee.py --status                     ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""".format(
        s2=str(DIRS["sentinel2"]).ljust(50),
        nlcd=str(DIRS["nlcd"]).ljust(50),
        naip=str(DIRS["naip"]).ljust(50),
    ))


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Descargar y organizar datos de Google Earth Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Estructura del proyecto:
  {PROJECT_ROOT}
  └── data/
      ├── raw/
      │   ├── sentinel2/   <- sentinel2_mosaic.tif
      │   ├── naip/        <- naip_subregion.tif
      │   ├── nlcd/        <- nlcd_4classes.tif
      │   └── gee_exports/ <- classification_rf.tif, training_samples.csv
      └── processed/

Ejemplos:
  python scripts/download_from_gee.py --setup
  python scripts/download_from_gee.py --status
  python scripts/download_from_gee.py --organize
  python scripts/download_from_gee.py --organize --source "C:/Users/Leonardo/Downloads"
        """
    )

    parser.add_argument(
        "--setup",
        action="store_true",
        help="Crear estructura de directorios"
    )

    parser.add_argument(
        "--status",
        action="store_true",
        help="Ver estado de archivos"
    )

    parser.add_argument(
        "--organize",
        action="store_true",
        help="Organizar archivos descargados"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Directorio fuente con archivos descargados"
    )

    parser.add_argument(
        "--instructions",
        action="store_true",
        help="Mostrar instrucciones detalladas"
    )

    args = parser.parse_args()

    # Si no hay argumentos, mostrar ayuda
    if not any([args.setup, args.status, args.organize, args.instructions]):
        parser.print_help()
        print("\n")
        print_status()
        return

    if args.setup:
        setup_directories()

    if args.organize:
        setup_directories()
        organize_files(args.source)

    if args.status:
        print_status()

    if args.instructions:
        print_instructions()


if __name__ == "__main__":
    main()
