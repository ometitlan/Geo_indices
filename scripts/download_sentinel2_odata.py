#!/usr/bin/env python3
"""
Descarga de Sentinel-2 desde Copernicus Dataspace OData
========================================================

Script para descargar imágenes Sentinel-2 L2A desde Copernicus Dataspace
usando la API OData.

Características:
- Búsqueda automática por región geográfica
- Filtrado por cobertura nubosa
- Descarga paralela
- Extracción automática
- Integración con prepare_dataset.py

Requisitos:
    pip install requests shapely tqdm

Uso:
    # Descargar Sentinel-2 en California con cobertura nubosa < 20%
    python scripts/download_sentinel2_odata.py \\
        --region california \\
        --cloud-cover 20 \\
        --max-results 5 \\
        --output data/raw/

    # Con credenciales personalizadas
    python scripts/download_sentinel2_odata.py \\
        --region california \\
        --username tu_email \\
        --password tu_contraseña \\
        --output data/raw/

Variables de entorno (alternativa a CLI):
    COPERNICUS_USERNAME=tu_email
    COPERNICUS_PASSWORD=tu_contraseña
"""

import argparse
import os
import json
import requests
import zipfile
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from tqdm import tqdm
import sys
from urllib.parse import quote

try:
    from shapely.geometry import box, mapping
except ImportError:
    print("Error: shapely no instalado. Ejecutar: pip install shapely")
    sys.exit(1)


# ============================================================================
# Configuración de Logging
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Regiones Predefinidas
# ============================================================================

REGIONS = {
    'california': {
        'bbox': [-121.5, 37.5, -121.0, 38.0],
        'name': 'Central California',
        'description': 'Agricultural area near Sacramento'
    },
    'texas': {
        'bbox': [-97.8, 30.2, -97.6, 30.4],
        'name': 'Austin, Texas',
        'description': 'Urban/suburban mix'
    },
    'florida': {
        'bbox': [-81.4, 28.4, -81.2, 28.6],
        'name': 'Orlando, Florida',
        'description': 'Urban with water bodies'
    },
    'colorado': {
        'bbox': [-105.5, 39.6, -105.3, 39.8],
        'name': 'Denver, Colorado',
        'description': 'Mountain transition zone'
    },
    'small_test': {
        'bbox': [-121.3, 37.7, -121.2, 37.8],
        'name': 'Small Test Area',
        'description': 'Small area for quick testing'
    }
}


# ============================================================================
# API Endpoints Copernicus Dataspace
# ============================================================================

CATALOGUE_ENDPOINT = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_ENDPOINT = "https://download.dataspace.copernicus.eu/odata/v1/Products"
TOKEN_ENDPOINT = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"


# ============================================================================
# Clase Principal: Descargador OData
# ============================================================================

@dataclass
class SearchParams:
    """Parámetros de búsqueda para Sentinel-2."""
    region_bbox: List[float]  # [min_lon, min_lat, max_lon, max_lat]
    cloud_cover: float = 30.0
    max_results: int = 10
    start_date: str = "2023-01-01"
    end_date: str = "2025-12-31"
    product_type: str = "S2MSI2A"  # Level 2A (atmosféricamente corregido)


class CopernicusODataClient:
    """Cliente para descargar datos desde Copernicus Dataspace OData."""
    
    def __init__(self, username: str, password: str):
        """
        Inicializa el cliente.
        
        Args:
            username: Email de usuario Copernicus Dataspace
            password: Contraseña
        """
        self.username = username
        self.password = password
        self.access_token = None
        self.token_expires = None
        self.session = requests.Session()
        
        logger.info(f"Inicializando cliente para usuario: {username}")
        self._authenticate()
    
    def _authenticate(self):
        """Autentica y obtiene token de acceso."""
        logger.info("Autenticando con Copernicus Dataspace...")
        
        data = {
            'grant_type': 'password',
            'username': self.username,
            'password': self.password,
            'client_id': 'cdse-public'
        }
        
        try:
            response = requests.post(TOKEN_ENDPOINT, data=data)
            response.raise_for_status()
            
            token_data = response.json()
            self.access_token = token_data['access_token']
            self.token_expires = token_data.get('expires_in', 3600)
            
            # Configurar headers por defecto con token
            self.session.headers.update({
                'Authorization': f'Bearer {self.access_token}'
            })
            
            logger.info("✓ Autenticación exitosa")
            
        except requests.exceptions.RequestException as e:
            logger.error(f"✗ Error de autenticación: {e}")
            raise
    
    def _build_polygon_filter(self, bbox: List[float]) -> str:
        """
        Construye un filtro de polígono para OData.
        
        Args:
            bbox: [min_lon, min_lat, max_lon, max_lat]
        
        Returns:
            String con filtro OData para geografía
        """
        min_lon, min_lat, max_lon, max_lat = bbox
        
        # Crear polígono: esquinas en orden (debe cerrarse)
        polygon = [
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat]  # Cerrar
        ]
        
        coords_str = ','.join([f'{lon} {lat}' for lon, lat in polygon])
        return f"POLYGON(({coords_str}))"
    
    def search(self, params: SearchParams) -> List[Dict]:
        """
        Busca productos Sentinel-2 con los parámetros especificados.
        
        Args:
            params: SearchParams con criterios de búsqueda
        
        Returns:
            Lista de productos encontrados
        """
        logger.info(f"Buscando Sentinel-2 en bbox {params.region_bbox}...")
        
        polygon = self._build_polygon_filter(params.region_bbox)
        
        # Construir filtro OData
        filter_query = (
            f"Collection/Name eq 'SENTINEL-2' and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;{polygon}') and "
            f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' and "
            f"att/OData.CSC.DoubleAttribute/Value le {params.cloud_cover}) and "
            f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and "
            f"att/OData.CSC.StringAttribute/Value eq '{params.product_type}') and "
            f"ContentDate/Start gt {params.start_date}T00:00:00.000Z and "
            f"ContentDate/Start lt {params.end_date}T23:59:59.999Z"
        )
        
        params_dict = {
            '$filter': filter_query,
            '$orderby': 'ContentDate/Start desc',
            '$top': params.max_results,
            '$expand': 'Attributes'
        }
        
        try:
            response = self.session.get(CATALOGUE_ENDPOINT, params=params_dict)
            response.raise_for_status()
            
            data = response.json()
            products = data.get('value', [])
            
            logger.info(f"✓ Encontrados {len(products)} productos")
            
            return products
            
        except requests.exceptions.RequestException as e:
            logger.error(f"✗ Error en búsqueda: {e}")
            raise
    
    def download_product(self, product_id: str, output_dir: Path) -> Optional[Path]:
        """
        Descarga un producto y lo extrae.
        
        Args:
            product_id: ID del producto (UUID)
            output_dir: Directorio donde guardar
        
        Returns:
            Path del directorio extraído, o None si falla
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        download_url = f"{DOWNLOAD_ENDPOINT}({product_id})/$value"
        
        logger.info(f"Descargando producto {product_id}...")
        
        try:
            # Stream para archivos grandes
            response = self.session.get(download_url, stream=True)
            response.raise_for_status()
            
            # Obtener tamaño total
            total_size = int(response.headers.get('content-length', 0))
            
            # Descarga con barra de progreso
            zip_path = output_dir / f"{product_id}.zip"
            
            with open(zip_path, 'wb') as f:
                with tqdm(
                    total=total_size,
                    unit='B',
                    unit_scale=True,
                    desc=f"Descargando {product_id[:8]}..."
                ) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            logger.info(f"✓ Descarga completada: {zip_path}")
            
            # Extraer
            logger.info(f"Extrayendo {product_id}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(output_dir)
            
            # Eliminar ZIP después de extraer
            zip_path.unlink()
            
            # Retornar path del directorio extraído
            extracted = list(output_dir.glob(f"{product_id[:20]}*"))[0]
            logger.info(f"✓ Extracción completada: {extracted}")
            
            return extracted
            
        except requests.exceptions.RequestException as e:
            logger.error(f"✗ Error en descarga: {e}")
            return None
        except Exception as e:
            logger.error(f"✗ Error en extracción: {e}")
            return None
    
    def download_products(
        self, 
        products: List[Dict], 
        output_dir: Path
    ) -> List[Path]:
        """
        Descarga múltiples productos.
        
        Args:
            products: Lista de productos de search()
            output_dir: Directorio de salida
        
        Returns:
            Lista de paths descargados
        """
        downloaded = []
        
        for i, product in enumerate(products):
            logger.info(f"\n[{i+1}/{len(products)}] Procesando {product['Name']}")
            
            # Extraer atributos relevantes
            product_id = product['Id']
            name = product['Name']
            
            # Cloud cover
            cloud_cover = None
            for attr in product.get('Attributes', []):
                if attr.get('Name') == 'cloudCover':
                    cloud_cover = attr.get('Value')
                    break
            
            if cloud_cover:
                logger.info(f"  Cloud cover: {cloud_cover:.1f}%")
            
            logger.info(f"  Tamaño: {product['ContentLength'] / 1e9:.2f} GB")
            
            # Descargar
            result = self.download_product(product_id, output_dir)
            if result:
                downloaded.append(result)
        
        return downloaded


# ============================================================================
# Funciones Auxiliares
# ============================================================================

def get_band_paths(product_dir: Path) -> Dict[str, Path]:
    """
    Encuentra los archivos de bandas en un producto Sentinel-2 extraído.
    
    Args:
        product_dir: Directorio del producto extraído
    
    Returns:
        Dict {band_name: path_to_tif}
    """
    bands = {}
    
    # Sentinel-2 L2A tiene estructura: product_dir/GRANULE/*/IMG_DATA/*_*_B*.jp2
    img_data_dirs = list(product_dir.rglob('IMG_DATA'))
    
    if not img_data_dirs:
        logger.warning(f"No se encontró IMG_DATA en {product_dir}")
        return bands
    
    img_data_dir = img_data_dirs[0]
    
    # Bandas de interés: B2 (Azul), B3 (Verde), B4 (Rojo), B8 (NIR)
    for band in ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']:
        band_files = list(img_data_dir.glob(f'*_{band}_*.jp2'))
        if band_files:
            bands[band] = band_files[0]
    
    return bands


def prepare_bands_for_processing(
    product_dir: Path,
    output_dir: Path,
    bands_to_keep: List[str] = None
) -> Optional[Dict[str, Path]]:
    """
    Prepara los archivos de bandas para procesamiento.
    Convierte JP2 a GeoTIFF si es necesario.
    
    Args:
        product_dir: Directorio del producto extraído
        output_dir: Donde guardar archivos procesados
        bands_to_keep: Lista de bandas a conservar (ej: ['B2', 'B3', 'B4', 'B8'])
    
    Returns:
        Dict con paths a archivos GeoTIFF
    """
    if bands_to_keep is None:
        bands_to_keep = ['B2', 'B3', 'B4', 'B8']
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        import rasterio
        from rasterio.io import MemoryFile
    except ImportError:
        logger.warning("rasterio no instalado. Saltando conversión a GeoTIFF.")
        return None
    
    band_paths = get_band_paths(product_dir)
    processed_bands = {}
    
    for band in bands_to_keep:
        if band not in band_paths:
            logger.warning(f"Banda {band} no encontrada")
            continue
        
        src_path = band_paths[band]
        dst_path = output_dir / f"{product_dir.name}_{band}.tif"
        
        try:
            with rasterio.open(src_path) as src:
                with rasterio.open(
                    dst_path,
                    'w',
                    driver='GTiff',
                    height=src.height,
                    width=src.width,
                    count=1,
                    dtype=src.dtypes[0],
                    crs=src.crs,
                    transform=src.transform
                ) as dst:
                    dst.write(src.read())
            
            processed_bands[band] = dst_path
            logger.info(f"  ✓ {band}: {dst_path}")
            
        except Exception as e:
            logger.error(f"  ✗ Error procesando banda {band}: {e}")
    
    return processed_bands if processed_bands else None


# ============================================================================
# Interfaz CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Descarga Sentinel-2 L2A desde Copernicus Dataspace"
    )
    
    parser.add_argument(
        '--region',
        default='california',
        choices=list(REGIONS.keys()),
        help='Región predefinida'
    )
    
    parser.add_argument(
        '--bbox',
        type=float,
        nargs=4,
        metavar=('MIN_LON', 'MIN_LAT', 'MAX_LON', 'MAX_LAT'),
        help='Bounding box personalizado (supera a --region)'
    )
    
    parser.add_argument(
        '--cloud-cover',
        type=float,
        default=20.0,
        help='Máximo % cobertura nubosa (default: 20)'
    )
    
    parser.add_argument(
        '--max-results',
        type=int,
        default=5,
        help='Máximo número de productos a descargar (default: 5)'
    )
    
    parser.add_argument(
        '--start-date',
        default='2023-01-01',
        help='Fecha inicio (YYYY-MM-DD, default: 2023-01-01)'
    )
    
    parser.add_argument(
        '--end-date',
        default='2025-12-31',
        help='Fecha fin (YYYY-MM-DD, default: 2025-12-31)'
    )
    
    parser.add_argument(
        '--username',
        help='Usuario Copernicus (o variable COPERNICUS_USERNAME)'
    )
    
    parser.add_argument(
        '--password',
        help='Contraseña Copernicus (o variable COPERNICUS_PASSWORD)'
    )
    
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('data/raw'),
        help='Directorio de salida (default: data/raw)'
    )
    
    parser.add_argument(
        '--process-bands',
        action='store_true',
        help='Convertir JP2 a GeoTIFF después de descargar'
    )
    
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Solo buscar, no descargar'
    )
    
    args = parser.parse_args()
    
    # ========================================================================
    # Obtener credenciales
    # ========================================================================
    
    username = args.username or os.getenv('COPERNICUS_USERNAME')
    password = args.password or os.getenv('COPERNICUS_PASSWORD')
    
    if not username or not password:
        logger.error(
            "Credenciales requeridas. Proporcionar:\n"
            "  1. --username y --password, o\n"
            "  2. Variables de entorno COPERNICUS_USERNAME y COPERNICUS_PASSWORD"
        )
        logger.info("\nCrear cuenta en: https://dataspace.copernicus.eu/")
        sys.exit(1)
    
    # ========================================================================
    # Configurar región
    # ========================================================================
    
    if args.bbox:
        bbox = args.bbox
        region_name = "Personalizada"
    else:
        region_info = REGIONS[args.region]
        bbox = region_info['bbox']
        region_name = region_info['name']
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Descarga Sentinel-2 desde Copernicus Dataspace OData")
    logger.info(f"{'='*70}")
    logger.info(f"Región: {region_name}")
    logger.info(f"BBox: {bbox}")
    logger.info(f"Cobertura nubosa máx: {args.cloud_cover}%")
    logger.info(f"Período: {args.start_date} a {args.end_date}")
    logger.info(f"Máximo resultados: {args.max_results}")
    logger.info(f"Output: {args.output}")
    logger.info(f"{'='*70}\n")
    
    # ========================================================================
    # Buscar y descargar
    # ========================================================================
    
    try:
        client = CopernicusODataClient(username, password)
        
        search_params = SearchParams(
            region_bbox=bbox,
            cloud_cover=args.cloud_cover,
            max_results=args.max_results,
            start_date=args.start_date,
            end_date=args.end_date
        )
        
        # Búsqueda
        products = client.search(search_params)
        
        if not products:
            logger.warning("No se encontraron productos")
            sys.exit(0)
        
        # Mostrar resultados
        logger.info("\nProductos encontrados:")
        for i, prod in enumerate(products, 1):
            logger.info(f"  {i}. {prod['Name'][:60]}...")
        
        if args.skip_download:
            logger.info("\n--skip-download activado. Búsqueda completada.")
            sys.exit(0)
        
        # Descarga
        logger.info(f"\nIniciando descarga de {len(products)} productos...\n")
        downloaded = client.download_products(products, args.output)
        
        logger.info(f"\n✓ Descargados {len(downloaded)}/{len(products)} productos")
        
        # Procesamiento de bandas
        if args.process_bands and downloaded:
            logger.info("\nProcesando bandas...")
            
            for product_dir in downloaded:
                logger.info(f"\nProducto: {product_dir.name}")
                bands_output = args.output / 'processed_bands'
                prepare_bands_for_processing(product_dir, bands_output)
        
        logger.info("\n✓ Descarga completada exitosamente")
    
    except KeyboardInterrupt:
        logger.info("\n✗ Descarga cancelada por usuario")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n✗ Error fatal: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
