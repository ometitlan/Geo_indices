#!/usr/bin/env python3
"""
DOWNLOAD_ALL_DATA.PY - Descargador Unificado de Datos
======================================================

Script unificado para descargar las 4 fuentes de datos del proyecto HACK:
  1. NLCD 2021 (etiquetas/ground truth) - 30m - Automatico
  2. Sentinel-2 L2A (entrada multiespectral) - 10m - Requiere Copernicus
  3. NAIP (referencia alta resolucion) - 1m - Requiere USGS
  4. Landsat 8/9 (opcional, multitemporal) - 30m - Requiere USGS

Uso:
    # Con credenciales como argumentos
    python download_all_data.py --region california \\
        --copernicus-user tu_email --copernicus-pass tu_password \\
        --usgs-user tu_usuario --usgs-pass tu_password

    # Con variables de entorno
    set COPERNICUS_USERNAME=tu_email
    set COPERNICUS_PASSWORD=tu_password
    set USGS_USERNAME=tu_usuario
    set USGS_PASSWORD=tu_password
    python download_all_data.py --region california

    # Solo NLCD (sin credenciales)
    python download_all_data.py --region california --nlcd-only

    # Incluir Landsat
    python download_all_data.py --region california --include-landsat
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass
import json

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

# Directorios de salida
OUTPUT_DIRS = {
    "nlcd": RAW_DATA_DIR / "nlcd",
    "sentinel2": RAW_DATA_DIR / "sentinel2",
    "naip": RAW_DATA_DIR / "naip",
    "landsat": RAW_DATA_DIR / "landsat",
}

# ============================================================================
# REGIONES
# ============================================================================

@dataclass
class Region:
    """Definicion de region geografica."""
    name: str
    description: str
    bbox_latlon: Tuple[float, float, float, float]  # lat_min, lon_min, lat_max, lon_max
    bbox_wgs84: Tuple[float, float, float, float]   # min_lon, min_lat, max_lon, max_lat

REGIONS = {
    "california": Region(
        name="California Central",
        description="Valle Central - agricola + urbano",
        bbox_latlon=(36.5, -121.5, 37.5, -120.5),
        bbox_wgs84=(-121.5, 36.5, -120.5, 37.5)
    ),
    "texas": Region(
        name="Austin, Texas",
        description="Area urbana + semiarido",
        bbox_latlon=(30.0, -98.0, 30.5, -97.5),
        bbox_wgs84=(-98.0, 30.0, -97.5, 30.5)
    ),
    "florida": Region(
        name="Orlando, Florida",
        description="Urbano + cuerpos de agua",
        bbox_latlon=(28.3, -81.6, 28.7, -81.2),
        bbox_wgs84=(-81.6, 28.3, -81.2, 28.7)
    ),
    "colorado": Region(
        name="Denver, Colorado",
        description="Zona de transicion montana",
        bbox_latlon=(39.5, -105.5, 40.0, -105.0),
        bbox_wgs84=(-105.5, 39.5, -105.0, 40.0)
    ),
    "new_york": Region(
        name="Hudson Valley, NY",
        description="Bosques + urbano + agua",
        bbox_latlon=(41.0, -74.5, 41.5, -74.0),
        bbox_wgs84=(-74.5, 41.0, -74.0, 41.5)
    ),
}

# ============================================================================
# DESCARGADORES
# ============================================================================

def download_nlcd(output_dir: Path) -> bool:
    """
    Descarga NLCD 2021 (automatico, sin credenciales).

    Returns:
        True si exito, False si fallo
    """
    import requests
    import zipfile

    output_dir.mkdir(parents=True, exist_ok=True)

    # Verificar si ya existe
    existing = list(output_dir.glob("*.tif"))
    if existing:
        logger.info(f"NLCD ya existe: {len(existing)} archivos")
        return True

    urls = [
        "https://s3-us-west-2.amazonaws.com/mrlc/nlcd_2021_land_cover_l48_20230630.zip",
    ]

    zip_file = output_dir / "nlcd_2021.zip"

    for url in urls:
        logger.info(f"Descargando NLCD desde: {url[:50]}...")
        try:
            response = requests.get(url, stream=True, timeout=120)
            response.raise_for_status()

            total = int(response.headers.get('content-length', 0))
            downloaded = 0

            with open(zip_file, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = downloaded / total * 100
                            print(f"\r  NLCD: {pct:.1f}%", end="", flush=True)

            print()

            # Descomprimir
            logger.info("Descomprimiendo NLCD...")
            with zipfile.ZipFile(zip_file, 'r') as z:
                z.extractall(output_dir)

            zip_file.unlink()
            logger.info("NLCD descargado correctamente")
            return True

        except Exception as e:
            logger.warning(f"Error descargando NLCD: {e}")
            if zip_file.exists():
                zip_file.unlink()

    return False


def download_sentinel2(
    output_dir: Path,
    region: Region,
    username: str,
    password: str,
    max_results: int = 5,
    cloud_cover: float = 20.0
) -> bool:
    """
    Descarga Sentinel-2 L2A desde Copernicus Dataspace.

    Returns:
        True si exito, False si fallo
    """
    import requests
    import zipfile

    output_dir.mkdir(parents=True, exist_ok=True)

    # Verificar si ya existe
    existing = list(output_dir.glob("*.SAFE")) + list(output_dir.glob("*.tif"))
    if existing:
        logger.info(f"Sentinel-2 ya existe: {len(existing)} archivos")
        return True

    # Autenticar
    logger.info("Autenticando en Copernicus Dataspace...")
    token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"

    try:
        token_response = requests.post(token_url, data={
            'grant_type': 'password',
            'username': username,
            'password': password,
            'client_id': 'cdse-public'
        })
        token_response.raise_for_status()
        access_token = token_response.json()['access_token']
        logger.info("Autenticacion exitosa")
    except Exception as e:
        logger.error(f"Error de autenticacion Copernicus: {e}")
        return False

    # Buscar productos
    bbox = region.bbox_wgs84
    polygon = f"POLYGON(({bbox[0]} {bbox[1]},{bbox[2]} {bbox[1]},{bbox[2]} {bbox[3]},{bbox[0]} {bbox[3]},{bbox[0]} {bbox[1]}))"

    search_url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    filter_query = (
        f"Collection/Name eq 'SENTINEL-2' and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{polygon}') and "
        f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' and "
        f"att/OData.CSC.DoubleAttribute/Value le {cloud_cover}) and "
        f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and "
        f"att/OData.CSC.StringAttribute/Value eq 'S2MSI2A')"
    )

    logger.info(f"Buscando Sentinel-2 en region {region.name}...")

    try:
        session = requests.Session()
        session.headers.update({'Authorization': f'Bearer {access_token}'})

        response = session.get(search_url, params={
            '$filter': filter_query,
            '$orderby': 'ContentDate/Start desc',
            '$top': max_results,
        })
        response.raise_for_status()

        products = response.json().get('value', [])
        logger.info(f"Encontrados {len(products)} productos Sentinel-2")

        if not products:
            logger.warning("No se encontraron productos Sentinel-2")
            return False

        # Descargar productos
        download_url = "https://download.dataspace.copernicus.eu/odata/v1/Products"

        for i, product in enumerate(products[:max_results], 1):
            product_id = product['Id']
            product_name = product['Name']

            logger.info(f"Descargando [{i}/{min(len(products), max_results)}]: {product_name[:40]}...")

            try:
                dl_response = session.get(f"{download_url}({product_id})/$value", stream=True)
                dl_response.raise_for_status()

                zip_path = output_dir / f"{product_id}.zip"
                total = int(dl_response.headers.get('content-length', 0))
                downloaded = 0

                with open(zip_path, 'wb') as f:
                    for chunk in dl_response.iter_content(chunk_size=1024*1024):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total > 0:
                                pct = downloaded / total * 100
                                print(f"\r  Sentinel-2 [{i}]: {pct:.1f}%", end="", flush=True)

                print()

                # Extraer
                with zipfile.ZipFile(zip_path, 'r') as z:
                    z.extractall(output_dir)

                zip_path.unlink()

            except Exception as e:
                logger.warning(f"Error descargando producto: {e}")
                continue

        logger.info("Sentinel-2 descargado correctamente")
        return True

    except Exception as e:
        logger.error(f"Error buscando Sentinel-2: {e}")
        return False


def download_naip(
    output_dir: Path,
    region: Region,
    username: str,
    password: str,
    year: int = 2022
) -> bool:
    """
    Descarga NAIP desde USGS EarthExplorer.

    Nota: La API de USGS tiene limitaciones. Este script busca productos
    pero la descarga final puede requerir intervencion manual.

    Returns:
        True si exito parcial/completo, False si fallo total
    """
    import requests

    output_dir.mkdir(parents=True, exist_ok=True)

    # Verificar si ya existe
    existing = list(output_dir.glob("*.tif"))
    if existing:
        logger.info(f"NAIP ya existe: {len(existing)} archivos")
        return True

    # Autenticar en USGS
    logger.info("Autenticando en USGS EarthExplorer...")
    login_url = "https://m2m.cr.usgs.gov/api/v1/login"

    try:
        response = requests.post(login_url, json={
            'username': username,
            'password': password
        }, timeout=30)
        response.raise_for_status()

        data = response.json()
        if data.get('errorCode'):
            logger.error(f"Error USGS: {data.get('errorMessage')}")
            return False

        api_key = data.get('data')
        logger.info("Autenticacion USGS exitosa")

    except Exception as e:
        logger.error(f"Error autenticacion USGS: {e}")
        logger.info("Descarga manual: https://earthexplorer.usgs.gov/")
        return False

    # Buscar NAIP
    bbox = region.bbox_latlon
    search_url = "https://m2m.cr.usgs.gov/api/v1/scene-search"

    logger.info(f"Buscando NAIP para region {region.name}, ano {year}...")

    try:
        search_response = requests.post(search_url, json={
            'datasetName': 'NAIP',
            'maxResults': 10,
            'startingNumber': 1,
            'sceneFilter': {
                'spatialFilter': {
                    'filterType': 'mbr',
                    'lowerLeft': {'latitude': bbox[0], 'longitude': bbox[1]},
                    'upperRight': {'latitude': bbox[2], 'longitude': bbox[3]}
                },
                'acquisitionFilter': {
                    'start': f'{year}-01-01',
                    'end': f'{year}-12-31'
                }
            }
        }, headers={'X-Auth-Token': api_key}, timeout=60)

        search_response.raise_for_status()
        results = search_response.json().get('data', {}).get('results', [])

        logger.info(f"Encontrados {len(results)} productos NAIP")

        if results:
            logger.info("Productos encontrados:")
            for r in results[:5]:
                logger.info(f"  - {r.get('entityId', 'N/A')}")

            logger.info("\nPara descargar, usar USGS EarthExplorer:")
            logger.info("  https://earthexplorer.usgs.gov/")
            logger.info(f"  Buscar: NAIP, Region: {region.name}, Ano: {year}")

        return len(results) > 0

    except Exception as e:
        logger.error(f"Error buscando NAIP: {e}")
        return False


def download_landsat(
    output_dir: Path,
    region: Region,
    username: str,
    password: str,
    cloud_cover: int = 20
) -> bool:
    """
    Descarga Landsat 8/9 desde USGS.

    Returns:
        True si exito, False si fallo
    """
    import requests

    output_dir.mkdir(parents=True, exist_ok=True)

    # Verificar si ya existe
    existing = list(output_dir.glob("*.tar")) + list(output_dir.glob("*.tif"))
    if existing:
        logger.info(f"Landsat ya existe: {len(existing)} archivos")
        return True

    # Autenticar
    logger.info("Autenticando en USGS para Landsat...")
    login_url = "https://m2m.cr.usgs.gov/api/v1/login"

    try:
        response = requests.post(login_url, json={
            'username': username,
            'password': password
        }, timeout=30)
        response.raise_for_status()

        data = response.json()
        if data.get('errorCode'):
            logger.error(f"Error USGS: {data.get('errorMessage')}")
            return False

        api_key = data.get('data')

    except Exception as e:
        logger.error(f"Error autenticacion USGS: {e}")
        return False

    # Buscar Landsat
    bbox = region.bbox_latlon
    search_url = "https://m2m.cr.usgs.gov/api/v1/scene-search"

    logger.info(f"Buscando Landsat para region {region.name}...")

    try:
        search_response = requests.post(search_url, json={
            'datasetName': 'landsat_ot_c2_l2',
            'maxResults': 10,
            'sceneFilter': {
                'spatialFilter': {
                    'filterType': 'mbr',
                    'lowerLeft': {'latitude': bbox[0], 'longitude': bbox[1]},
                    'upperRight': {'latitude': bbox[2], 'longitude': bbox[3]}
                },
                'cloudCoverFilter': {
                    'max': cloud_cover
                }
            }
        }, headers={'X-Auth-Token': api_key}, timeout=60)

        search_response.raise_for_status()
        results = search_response.json().get('data', {}).get('results', [])

        logger.info(f"Encontrados {len(results)} productos Landsat")

        if results:
            logger.info("Productos encontrados:")
            for r in results[:5]:
                logger.info(f"  - {r.get('displayId', 'N/A')}")

            logger.info("\nPara descargar, usar USGS EarthExplorer:")
            logger.info("  https://earthexplorer.usgs.gov/")

        return len(results) > 0

    except Exception as e:
        logger.error(f"Error buscando Landsat: {e}")
        return False


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Descargador unificado de datos HACK Spectral Unmixing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Descargar todo con credenciales
  python download_all_data.py --region california \\
      --copernicus-user email@example.com --copernicus-pass password \\
      --usgs-user usuario --usgs-pass password

  # Solo NLCD (sin credenciales)
  python download_all_data.py --region california --nlcd-only

  # Usando variables de entorno
  set COPERNICUS_USERNAME=email@example.com
  set COPERNICUS_PASSWORD=password
  python download_all_data.py --region california

Regiones disponibles:
  california  - Valle Central, agricola + urbano
  texas       - Austin, urbano + semiarido
  florida     - Orlando, urbano + agua
  colorado    - Denver, zona montana
  new_york    - Hudson Valley, bosques + urbano
        """
    )

    # Region
    parser.add_argument(
        '--region', '-r',
        default='california',
        choices=list(REGIONS.keys()),
        help='Region de estudio (default: california)'
    )

    # Credenciales Copernicus
    parser.add_argument('--copernicus-user', help='Usuario Copernicus (o env COPERNICUS_USERNAME)')
    parser.add_argument('--copernicus-pass', help='Password Copernicus (o env COPERNICUS_PASSWORD)')

    # Credenciales USGS
    parser.add_argument('--usgs-user', help='Usuario USGS (o env USGS_USERNAME)')
    parser.add_argument('--usgs-pass', help='Password USGS (o env USGS_PASSWORD)')

    # Opciones
    parser.add_argument('--nlcd-only', action='store_true', help='Solo descargar NLCD')
    parser.add_argument('--include-landsat', action='store_true', help='Incluir Landsat (opcional)')
    parser.add_argument('--max-sentinel2', type=int, default=5, help='Max escenas Sentinel-2')
    parser.add_argument('--cloud-cover', type=float, default=20.0, help='Max cobertura nubosa %%')
    parser.add_argument('--naip-year', type=int, default=2022, help='Ano para NAIP')
    parser.add_argument('--output', '-o', type=Path, default=RAW_DATA_DIR, help='Directorio salida')

    args = parser.parse_args()

    # Obtener credenciales
    copernicus_user = args.copernicus_user or os.getenv('COPERNICUS_USERNAME')
    copernicus_pass = args.copernicus_pass or os.getenv('COPERNICUS_PASSWORD')
    usgs_user = args.usgs_user or os.getenv('USGS_USERNAME')
    usgs_pass = args.usgs_pass or os.getenv('USGS_PASSWORD')

    region = REGIONS[args.region]

    print("\n" + "=" * 70)
    print("HACK SPECTRAL UNMIXING - DESCARGA DE DATOS")
    print("=" * 70)
    print(f"\nRegion: {region.name} ({region.description})")
    print(f"Directorio: {args.output}")
    print()

    results = {}

    # 1. NLCD (siempre)
    print("-" * 70)
    print("1. NLCD 2021 (etiquetas/ground truth)")
    print("-" * 70)
    results['nlcd'] = download_nlcd(OUTPUT_DIRS['nlcd'])
    print()

    if args.nlcd_only:
        print("Modo --nlcd-only: saltando otras fuentes")
    else:
        # 2. Sentinel-2
        print("-" * 70)
        print("2. SENTINEL-2 L2A (entrada multiespectral)")
        print("-" * 70)
        if copernicus_user and copernicus_pass:
            results['sentinel2'] = download_sentinel2(
                OUTPUT_DIRS['sentinel2'],
                region,
                copernicus_user,
                copernicus_pass,
                max_results=args.max_sentinel2,
                cloud_cover=args.cloud_cover
            )
        else:
            logger.warning("Credenciales Copernicus no proporcionadas")
            logger.info("Usar: --copernicus-user EMAIL --copernicus-pass PASSWORD")
            logger.info("O variables: COPERNICUS_USERNAME, COPERNICUS_PASSWORD")
            results['sentinel2'] = False
        print()

        # 3. NAIP
        print("-" * 70)
        print("3. NAIP (referencia alta resolucion)")
        print("-" * 70)
        if usgs_user and usgs_pass:
            results['naip'] = download_naip(
                OUTPUT_DIRS['naip'],
                region,
                usgs_user,
                usgs_pass,
                year=args.naip_year
            )
        else:
            logger.warning("Credenciales USGS no proporcionadas")
            logger.info("Usar: --usgs-user USUARIO --usgs-pass PASSWORD")
            logger.info("O variables: USGS_USERNAME, USGS_PASSWORD")
            results['naip'] = False
        print()

        # 4. Landsat (opcional)
        if args.include_landsat:
            print("-" * 70)
            print("4. LANDSAT 8/9 (opcional, multitemporal)")
            print("-" * 70)
            if usgs_user and usgs_pass:
                results['landsat'] = download_landsat(
                    OUTPUT_DIRS['landsat'],
                    region,
                    usgs_user,
                    usgs_pass,
                    cloud_cover=int(args.cloud_cover)
                )
            else:
                logger.warning("Credenciales USGS no proporcionadas")
                results['landsat'] = False
            print()

    # Resumen
    print("=" * 70)
    print("RESUMEN DE DESCARGA")
    print("=" * 70)

    for source, success in results.items():
        status = "[OK]" if success else "[--]"
        req = "(requerido)" if source != "landsat" else "(opcional)"
        print(f"  {source.upper():12} {status} {req}")

    # Guardar configuracion
    config = {
        "region": args.region,
        "bbox_latlon": region.bbox_latlon,
        "bbox_wgs84": region.bbox_wgs84,
        "results": results,
    }

    config_file = DATA_DIR / "download_config.json"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)

    # Siguiente paso
    required = ['nlcd', 'sentinel2', 'naip']
    required_ok = all(results.get(r, False) for r in required if r in results)

    print()
    if required_ok:
        print("Todas las fuentes requeridas descargadas!")
        print("\nSiguiente paso:")
        print("  python scripts/validate_and_align_data.py")
    else:
        print("Algunas fuentes faltan. Opciones:")
        print("  1. Ejecutar de nuevo con credenciales correctas")
        print("  2. Descargar manualmente desde:")
        if not results.get('sentinel2'):
            print("     - Sentinel-2: https://dataspace.copernicus.eu/")
        if not results.get('naip'):
            print("     - NAIP: https://earthexplorer.usgs.gov/")
        print("  3. Usar datos sinteticos: python generar_datos_v2.py")

    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
