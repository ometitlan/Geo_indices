#!/usr/bin/env python3
"""
SETUP_DATABASES.PY - Gestor de Bases de Datos
==============================================

Script maestro para descargar y configurar las 4 fuentes de datos:
  1. NLCD 2021 (etiquetas/ground truth) - 30m
  2. Sentinel-2 L2A (entrada multiespectral) - 10m
  3. NAIP (referencia alta resolucion) - 1m
  4. Landsat 8/9 (opcional, multitemporal) - 30m

Uso:
    python setup_databases.py status
    python setup_databases.py nlcd
    python setup_databases.py sentinel2 --region california
    python setup_databases.py naip --region california
    python setup_databases.py landsat --region california
    python setup_databases.py setup-wizard
    python setup_databases.py all --region california
"""

import os
import sys
import logging
import argparse
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import json

try:
    import requests
except ImportError:
    print("Error: requests no instalado. Ejecutar: pip install requests")
    sys.exit(1)

# ============================================================================
# CONFIGURACION
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

# Directorios para cada fuente
DIRS = {
    "nlcd": RAW_DATA_DIR / "nlcd",
    "sentinel2": RAW_DATA_DIR / "sentinel2",
    "naip": RAW_DATA_DIR / "naip",
    "landsat": RAW_DATA_DIR / "landsat",
}

# ============================================================================
# REGIONES PREDEFINIDAS
# ============================================================================

@dataclass
class Region:
    """Definicion de una region geografica."""
    name: str
    description: str
    bbox: Tuple[float, float, float, float]  # (lat_min, lon_min, lat_max, lon_max)
    bbox_wgs84: Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat) para APIs

REGIONS: Dict[str, Region] = {
    "california": Region(
        name="California Central",
        description="Valle Central - agricola + urbano",
        bbox=(36.5, -121.5, 37.5, -120.5),
        bbox_wgs84=(-121.5, 36.5, -120.5, 37.5)
    ),
    "texas": Region(
        name="Austin, Texas",
        description="Area urbana + semiarido",
        bbox=(30.0, -98.0, 30.5, -97.5),
        bbox_wgs84=(-98.0, 30.0, -97.5, 30.5)
    ),
    "florida": Region(
        name="Orlando, Florida",
        description="Urbano + cuerpos de agua",
        bbox=(28.3, -81.6, 28.7, -81.2),
        bbox_wgs84=(-81.6, 28.3, -81.2, 28.7)
    ),
    "colorado": Region(
        name="Denver, Colorado",
        description="Zona de transicion montana",
        bbox=(39.5, -105.5, 40.0, -105.0),
        bbox_wgs84=(-105.5, 39.5, -105.0, 40.0)
    ),
    "new_york": Region(
        name="Hudson Valley, NY",
        description="Bosques + urbano + agua",
        bbox=(41.0, -74.5, 41.5, -74.0),
        bbox_wgs84=(-74.5, 41.0, -74.0, 41.5)
    ),
}

# ============================================================================
# NLCD DOWNLOADER
# ============================================================================

class NLCDDownloader:
    """Descargador de NLCD 2021 Land Cover."""

    # URLs de descarga (en orden de preferencia)
    URLS = [
        "https://s3-us-west-2.amazonaws.com/mrlc/nlcd_2021_land_cover_l48_20230630.zip",
        "https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/metadata/NLCD_2021_Land_Cover_L48.zip",
    ]

    @staticmethod
    def download(output_dir: Path, region: Optional[Region] = None) -> bool:
        """
        Descarga NLCD 2021.

        Args:
            output_dir: Directorio de salida
            region: Region para recortar (opcional, requiere rasterio)

        Returns:
            True si exito, False si fallo
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 60)
        logger.info("DESCARGA: NLCD 2021 Land Cover")
        logger.info("=" * 60)
        logger.info(f"Destino: {output_dir}")

        # Verificar si ya existe
        existing = list(output_dir.glob("*.tif"))
        if existing:
            logger.info(f"NLCD ya existe: {len(existing)} archivos encontrados")
            return True

        zip_file = output_dir / "nlcd_2021.zip"

        for i, url in enumerate(NLCDDownloader.URLS, 1):
            logger.info(f"Intento {i}/{len(NLCDDownloader.URLS)}: {url[:60]}...")

            try:
                response = requests.get(url, stream=True, timeout=60)
                response.raise_for_status()

                total_size = int(response.headers.get('content-length', 0))
                downloaded = 0

                with open(zip_file, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=1024*1024):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                pct = downloaded / total_size * 100
                                print(f"\r  Progreso: {pct:.1f}% ({downloaded/1024/1024:.1f} MB)", end="")

                print()
                logger.info("Descarga completada")

                # Descomprimir
                logger.info("Descomprimiendo...")
                with zipfile.ZipFile(zip_file, 'r') as z:
                    z.extractall(output_dir)

                # Limpiar ZIP
                zip_file.unlink()

                logger.info("NLCD 2021 listo")
                return True

            except Exception as e:
                logger.warning(f"Fallo: {e}")
                if zip_file.exists():
                    zip_file.unlink()
                continue

        logger.error("Todas las URLs fallaron")
        logger.info("Descarga manual: https://www.mrlc.gov/data")
        return False


# ============================================================================
# SENTINEL-2 GUIDE
# ============================================================================

class Sentinel2Guide:
    """Guia y ayuda para descargar Sentinel-2."""

    @staticmethod
    def show(region: Region):
        """Muestra instrucciones para descargar Sentinel-2."""
        bbox = region.bbox_wgs84

        print("\n" + "=" * 70)
        print("GUIA DE DESCARGA: SENTINEL-2 L2A (10m)")
        print("=" * 70)
        print(f"\nRegion: {region.name}")
        print(f"Descripcion: {region.description}")
        print(f"Bounding Box: {bbox}")
        print("\n" + "-" * 70)
        print("OPCION 1: Copernicus Data Space (Recomendado)")
        print("-" * 70)
        print("1. Crear cuenta: https://dataspace.copernicus.eu/")
        print("2. Ir a Browser: https://browser.dataspace.copernicus.eu/")
        print("3. Dibujar area de interes o usar coordenadas")
        print("4. Filtrar:")
        print("   - Satelite: Sentinel-2")
        print("   - Nivel: L2A (Surface Reflectance)")
        print("   - Cobertura nubosa: < 20%")
        print("5. Descargar 3-5 escenas")
        print(f"6. Guardar en: {DIRS['sentinel2']}")
        print("\n" + "-" * 70)
        print("OPCION 2: Script Automatico")
        print("-" * 70)
        print("python scripts/download_sentinel2_odata.py \\")
        print(f"    --region {[k for k,v in REGIONS.items() if v==region][0]} \\")
        print("    --cloud-cover 20 \\")
        print("    --max-results 5 \\")
        print("    --username TU_EMAIL \\")
        print("    --password TU_PASSWORD")
        print("\n" + "-" * 70)
        print("BANDAS REQUERIDAS:")
        print("-" * 70)
        print("  B02 (Blue)  - 10m")
        print("  B03 (Green) - 10m")
        print("  B04 (Red)   - 10m")
        print("  B08 (NIR)   - 10m")
        print("=" * 70 + "\n")


# ============================================================================
# NAIP GUIDE
# ============================================================================

class NAIPGuide:
    """Guia y ayuda para descargar NAIP."""

    @staticmethod
    def show(region: Region):
        """Muestra instrucciones para descargar NAIP."""
        bbox = region.bbox

        print("\n" + "=" * 70)
        print("GUIA DE DESCARGA: NAIP (1m)")
        print("=" * 70)
        print(f"\nRegion: {region.name}")
        print(f"Descripcion: {region.description}")
        print(f"Bounding Box (lat/lon): {bbox}")
        print("\n" + "-" * 70)
        print("OPCION 1: USGS EarthExplorer (Recomendado)")
        print("-" * 70)
        print("1. Crear cuenta: https://ers.cr.usgs.gov/register")
        print("2. Ir a: https://earthexplorer.usgs.gov/")
        print("3. Pestaña 'Search Criteria':")
        print(f"   - Coordenadas: {bbox[0]:.2f}N, {bbox[1]:.2f}W a {bbox[2]:.2f}N, {bbox[3]:.2f}W")
        print("4. Pestaña 'Data Sets':")
        print("   - Aerial Imagery > NAIP")
        print("   - Seleccionar anos recientes (2020-2023)")
        print("5. Pestaña 'Results':")
        print("   - Descargar 3-5 tiles GeoTIFF")
        print(f"6. Guardar en: {DIRS['naip']}")
        print("\n" + "-" * 70)
        print("OPCION 2: Script Automatico")
        print("-" * 70)
        print("python scripts/download_usgs_data.py \\")
        print("    --dataset NAIP \\")
        print(f"    --bbox {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]} \\")
        print("    --year 2022 \\")
        print("    --username TU_USUARIO \\")
        print("    --password TU_PASSWORD")
        print("\n" + "-" * 70)
        print("ESPECIFICACIONES:")
        print("-" * 70)
        print("  Resolucion: 1 metro")
        print("  Bandas: 4 (RGBI - Rojo, Verde, Azul, Infrarrojo)")
        print("  Formato: GeoTIFF")
        print("  Cobertura: Solo USA continental")
        print("=" * 70 + "\n")


# ============================================================================
# LANDSAT GUIDE
# ============================================================================

class LandsatGuide:
    """Guia y ayuda para descargar Landsat."""

    @staticmethod
    def show(region: Region):
        """Muestra instrucciones para descargar Landsat."""
        bbox = region.bbox

        print("\n" + "=" * 70)
        print("GUIA DE DESCARGA: LANDSAT 8/9 L2 (30m) - OPCIONAL")
        print("=" * 70)
        print(f"\nRegion: {region.name}")
        print(f"Descripcion: {region.description}")
        print(f"Bounding Box: {bbox}")
        print("\n" + "-" * 70)
        print("PROPOSITO:")
        print("-" * 70)
        print("  - Serie temporal larga y consistente")
        print("  - Analisis multitemporal")
        print("  - Comparacion con Sentinel-2")
        print("  - NO es requerido para entrenamiento basico")
        print("\n" + "-" * 70)
        print("OPCION 1: USGS EarthExplorer")
        print("-" * 70)
        print("1. Ir a: https://earthexplorer.usgs.gov/")
        print("2. Buscar: Landsat > Landsat Collection 2 Level-2")
        print("3. Filtrar:")
        print("   - Landsat 8-9 OLI/TIRS C2 L2")
        print("   - Cobertura nubosa < 20%")
        print("4. Descargar escenas")
        print(f"5. Guardar en: {DIRS['landsat']}")
        print("\n" + "-" * 70)
        print("OPCION 2: Script Automatico")
        print("-" * 70)
        print("python scripts/download_usgs_data.py \\")
        print("    --dataset LANDSAT_8 \\")
        print(f"    --bbox {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]} \\")
        print("    --cloud-cover 20 \\")
        print("    --username TU_USUARIO \\")
        print("    --password TU_PASSWORD")
        print("\n" + "-" * 70)
        print("BANDAS UTILES:")
        print("-" * 70)
        print("  B2 (Blue)   - 30m")
        print("  B3 (Green)  - 30m")
        print("  B4 (Red)    - 30m")
        print("  B5 (NIR)    - 30m")
        print("  B6 (SWIR1)  - 30m")
        print("  B7 (SWIR2)  - 30m")
        print("=" * 70 + "\n")


# ============================================================================
# STATUS CHECKER
# ============================================================================

class StatusChecker:
    """Verificador de estado de las bases de datos."""

    @staticmethod
    def check() -> Dict[str, dict]:
        """
        Verifica el estado de todas las fuentes de datos.

        Returns:
            Dict con informacion de cada fuente
        """
        status = {}

        print("\n" + "=" * 70)
        print("ESTADO DE BASES DE DATOS - HACK SPECTRAL UNMIXING")
        print("=" * 70 + "\n")

        for name, dir_path in DIRS.items():
            info = {
                "exists": dir_path.exists(),
                "files": 0,
                "size_mb": 0,
                "ready": False,
            }

            if dir_path.exists():
                # Contar archivos segun tipo
                if name == "sentinel2":
                    files = list(dir_path.glob("*.SAFE")) + list(dir_path.glob("*.tif"))
                elif name == "landsat":
                    files = list(dir_path.glob("*.tar")) + list(dir_path.glob("*.tif"))
                else:
                    files = list(dir_path.glob("*.tif"))

                info["files"] = len(files)

                # Calcular tamano
                try:
                    total_size = 0
                    for f in dir_path.rglob("*"):
                        if f.is_file():
                            total_size += f.stat().st_size
                    info["size_mb"] = total_size / (1024 * 1024)
                except:
                    pass

                info["ready"] = info["files"] > 0

            status[name] = info

            # Mostrar
            icon = "[OK]" if info["ready"] else "[--]"
            required = "(REQUERIDO)" if name != "landsat" else "(opcional)"
            print(f"{name.upper():12} {icon}")
            print(f"  Archivos: {info['files']}")
            print(f"  Tamano:   {info['size_mb']:.1f} MB")
            print(f"  Estado:   {'Listo' if info['ready'] else 'Pendiente'} {required}")
            print()

        # Resumen
        required = ["nlcd", "sentinel2", "naip"]
        ready_count = sum(1 for n in required if status[n]["ready"])
        total_required = len(required)

        print("-" * 70)
        print(f"RESUMEN: {ready_count}/{total_required} bases de datos requeridas listas")

        if status["landsat"]["ready"]:
            print("         + Landsat (opcional) disponible")

        if ready_count == total_required:
            print("\nSistema LISTO para procesar datos")
            print("Siguiente paso: python scripts/validate_and_align_data.py")
        else:
            print("\nFaltan datos. Ejecutar:")
            if not status["nlcd"]["ready"]:
                print("  python setup_databases.py nlcd")
            if not status["sentinel2"]["ready"]:
                print("  python setup_databases.py sentinel2")
            if not status["naip"]["ready"]:
                print("  python setup_databases.py naip")

        print("=" * 70 + "\n")

        return status


# ============================================================================
# WIZARD INTERACTIVO
# ============================================================================

def wizard():
    """Asistente interactivo para configurar bases de datos."""
    print("\n" + "=" * 70)
    print("ASISTENTE DE CONFIGURACION - HACK SPECTRAL UNMIXING")
    print("=" * 70)
    print("\nEste asistente te guiara para descargar las 4 fuentes de datos:")
    print("  1. NLCD 2021     - Etiquetas/ground truth (30m)")
    print("  2. Sentinel-2    - Entrada multiespectral (10m)")
    print("  3. NAIP          - Referencia alta resolucion (1m)")
    print("  4. Landsat 8/9   - Analisis multitemporal (30m) [opcional]")
    print()

    # Crear directorios
    logger.info("Creando estructura de directorios...")
    for dir_path in DIRS.values():
        dir_path.mkdir(parents=True, exist_ok=True)
    logger.info("Directorios creados\n")

    # Seleccionar region
    print("Selecciona una region de estudio:")
    for i, (key, region) in enumerate(REGIONS.items(), 1):
        print(f"  {i}. {key:12} - {region.description}")

    choice = input("\nNumero (1-5, default=1): ").strip() or "1"
    try:
        region_key = list(REGIONS.keys())[int(choice) - 1]
    except:
        region_key = "california"

    region = REGIONS[region_key]
    print(f"\nRegion seleccionada: {region.name}\n")

    # Guardar configuracion
    config = {
        "region": region_key,
        "bbox": region.bbox,
        "bbox_wgs84": region.bbox_wgs84,
    }
    config_file = DATA_DIR / "download_config.json"
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)

    # 1. NLCD
    print("-" * 70)
    print("1. NLCD 2021 (automatico, sin credenciales)")
    print("-" * 70)
    download = input("Descargar NLCD ahora? (s/n, default=s): ").strip().lower() or "s"
    if download == "s":
        success = NLCDDownloader.download(DIRS["nlcd"], region)
        if success:
            print("[OK] NLCD descargado\n")
        else:
            print("[!] Fallo - descarga manual necesaria\n")

    # 2. Sentinel-2
    print("-" * 70)
    print("2. SENTINEL-2 (requiere cuenta Copernicus)")
    print("-" * 70)
    show = input("Ver instrucciones de descarga? (s/n, default=s): ").strip().lower() or "s"
    if show == "s":
        Sentinel2Guide.show(region)

    # 3. NAIP
    print("-" * 70)
    print("3. NAIP (requiere cuenta USGS)")
    print("-" * 70)
    show = input("Ver instrucciones de descarga? (s/n, default=s): ").strip().lower() or "s"
    if show == "s":
        NAIPGuide.show(region)

    # 4. Landsat
    print("-" * 70)
    print("4. LANDSAT (opcional, requiere cuenta USGS)")
    print("-" * 70)
    show = input("Ver instrucciones de descarga? (s/n, default=n): ").strip().lower() or "n"
    if show == "s":
        LandsatGuide.show(region)

    # Estado final
    print("\n" + "=" * 70)
    print("SIGUIENTE PASO")
    print("=" * 70)
    print("\nCuando hayas descargado los datos, ejecuta:")
    print("  python setup_databases.py status")
    print("\nLuego valida los datos:")
    print("  python scripts/validate_and_align_data.py")
    print("\nY prepara el dataset:")
    print("  python scripts/prepare_dataset.py")
    print("=" * 70 + "\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Gestor de bases de datos HACK Spectral Unmixing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python setup_databases.py status
  python setup_databases.py nlcd
  python setup_databases.py sentinel2 --region california
  python setup_databases.py naip --region texas
  python setup_databases.py landsat --region florida
  python setup_databases.py setup-wizard
  python setup_databases.py all --region california
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Comando a ejecutar')

    # Status
    subparsers.add_parser('status', help='Ver estado de bases de datos')

    # NLCD
    nlcd_parser = subparsers.add_parser('nlcd', help='Descargar NLCD 2021')
    nlcd_parser.add_argument('--output', '-o', type=Path, default=DIRS["nlcd"])

    # Sentinel-2
    s2_parser = subparsers.add_parser('sentinel2', help='Guia para Sentinel-2')
    s2_parser.add_argument('--region', '-r', default='california', choices=list(REGIONS.keys()))

    # NAIP
    naip_parser = subparsers.add_parser('naip', help='Guia para NAIP')
    naip_parser.add_argument('--region', '-r', default='california', choices=list(REGIONS.keys()))

    # Landsat
    landsat_parser = subparsers.add_parser('landsat', help='Guia para Landsat')
    landsat_parser.add_argument('--region', '-r', default='california', choices=list(REGIONS.keys()))

    # Wizard
    subparsers.add_parser('setup-wizard', help='Asistente interactivo')

    # All
    all_parser = subparsers.add_parser('all', help='Mostrar guias para todas las fuentes')
    all_parser.add_argument('--region', '-r', default='california', choices=list(REGIONS.keys()))

    args = parser.parse_args()

    # Ejecutar comando
    if args.command == 'status':
        StatusChecker.check()

    elif args.command == 'nlcd':
        success = NLCDDownloader.download(args.output)
        sys.exit(0 if success else 1)

    elif args.command == 'sentinel2':
        Sentinel2Guide.show(REGIONS[args.region])

    elif args.command == 'naip':
        NAIPGuide.show(REGIONS[args.region])

    elif args.command == 'landsat':
        LandsatGuide.show(REGIONS[args.region])

    elif args.command == 'setup-wizard':
        wizard()

    elif args.command == 'all':
        region = REGIONS[args.region]
        print(f"\n{'='*70}")
        print(f"GUIAS DE DESCARGA PARA REGION: {region.name}")
        print(f"{'='*70}\n")

        NLCDDownloader.download(DIRS["nlcd"], region)
        Sentinel2Guide.show(region)
        NAIPGuide.show(region)
        LandsatGuide.show(region)

    else:
        # Menu por defecto
        print("\n" + "=" * 70)
        print("HACK SPECTRAL UNMIXING - GESTOR DE BASES DE DATOS")
        print("=" * 70)
        print("\nComandos disponibles:")
        print("  status       - Ver estado de descargas")
        print("  nlcd         - Descargar NLCD 2021 (automatico)")
        print("  sentinel2    - Guia para Sentinel-2")
        print("  naip         - Guia para NAIP")
        print("  landsat      - Guia para Landsat (opcional)")
        print("  setup-wizard - Asistente interactivo")
        print("  all          - Mostrar todas las guias")
        print("\nUso:")
        print("  python setup_databases.py status")
        print("  python setup_databases.py nlcd")
        print("  python setup_databases.py sentinel2 --region california")
        print("  python setup_databases.py setup-wizard")
        print("\nRegiones disponibles:")
        for key, region in REGIONS.items():
            print(f"  {key:12} - {region.description}")
        print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
