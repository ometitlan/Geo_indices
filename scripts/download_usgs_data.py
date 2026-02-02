#!/usr/bin/env python3
"""
USGS Data Downloader: NAIP + NLCD + Landsat
=============================================

Descargador programático de datos USGS EarthExplorer.
Requiere credenciales de USGS (registro gratuito).

Uso:
    python download_usgs_data.py --dataset NAIP --bbox 36 -120.5 37 -119.5
    python download_usgs_data.py --dataset NLCD --output data/raw/nlcd/
    python download_usgs_data.py --dataset LANDSAT --region california

Dependencias:
    pip install usgsdownload rasterio shapely requests
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional
from datetime import datetime, timedelta
import requests
from requests.auth import HTTPBasicAuth


# ============================================================================
# Configuración
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# URLs de USGS EarthExplorer API
USGS_API_BASE = "https://m2m.cr.usgs.gov/api/v1"
USGS_ENDPOINTS = {
    "login": f"{USGS_API_BASE}/login",
    "search": f"{USGS_API_BASE}/search",
    "download": f"{USGS_API_BASE}/download",
    "datasets": f"{USGS_API_BASE}/datasets",
}

# Mapeo de dataset names a IDs USGS
DATASET_IDS = {
    "NAIP": "NAIP",
    "NLCD": "USGS_NLCD",  
    "LANDSAT_8": "LANDSAT_8_C2_L2",
    "LANDSAT_9": "LANDSAT_9_C2_L2",
}


# ============================================================================
# USGS EarthExplorer Client
# ============================================================================

class USGSClient:
    """Cliente para descargar datos de USGS EarthExplorer."""
    
    def __init__(self, username: str, password: str):
        """
        Inicializar cliente USGS.
        
        Args:
            username: Usuario registrado en USGS
            password: Contraseña
        """
        self.username = username
        self.password = password
        self.session_key = None
        self.session = requests.Session()
        
        self._authenticate()
    
    def _authenticate(self):
        """Autenticar en USGS."""
        logger.info("Autenticando en USGS EarthExplorer...")
        
        try:
            response = self.session.post(
                USGS_ENDPOINTS["login"],
                json={"username": self.username, "password": self.password},
                timeout=10
            )
            response.raise_for_status()
            
            data = response.json()
            if data.get("status") != "OK":
                raise ValueError(f"Auth failed: {data.get('error_message')}")
            
            self.session_key = data["data"]["sessionToken"]
            logger.info("✅ Autenticación exitosa")
            
        except Exception as e:
            logger.error(f"❌ Fallo en autenticación: {e}")
            raise
    
    def search_naip(self, bbox: Tuple[float, float, float, float], 
                   year: int = 2022) -> List[dict]:
        """
        Buscar imágenes NAIP.
        
        Args:
            bbox: (lat_min, lon_min, lat_max, lon_max)
            year: Año de imágenes (2010-2023)
        
        Returns:
            Lista de productos NAIP encontrados
        """
        logger.info(f"Buscando NAIP para bbox={bbox}, year={year}...")
        
        # NAIP es especial - usar OGC WMS bounds
        # Nota: USGS API tiene límites, usar EarthExplorer web es más confiable
        
        query = {
            "datasetName": "NAIP",
            "spatialFilter": {
                "filterType": "mbr",
                "lowerLeft": {"latitude": bbox[0], "longitude": bbox[1]},
                "upperRight": {"latitude": bbox[2], "longitude": bbox[3]}
            },
            "temporalFilter": {
                "startDate": f"{year}-01-01",
                "endDate": f"{year}-12-31"
            },
            "maxResults": 100,
            "sessionToken": self.session_key
        }
        
        try:
            response = self.session.post(
                USGS_ENDPOINTS["search"],
                json=query,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            results = data.get("data", {}).get("results", [])
            logger.info(f"✅ Encontrados {len(results)} productos NAIP")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error en búsqueda: {e}")
            return []
    
    def search_landsat(self, bbox: Tuple[float, float, float, float],
                      dataset: str = "LANDSAT_8",
                      cloud_cover: int = 20,
                      days_back: int = 90) -> List[dict]:
        """
        Buscar imágenes Landsat-8/9 L2.
        
        Args:
            bbox: (lat_min, lon_min, lat_max, lon_max)
            dataset: "LANDSAT_8" o "LANDSAT_9"
            cloud_cover: Cobertura nubosa máxima (%)
            days_back: Días hacia atrás desde hoy
        
        Returns:
            Lista de productos Landsat
        """
        logger.info(f"Buscando {dataset} (nubosidad ≤ {cloud_cover}%)...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        query = {
            "datasetName": DATASET_IDS[dataset],
            "spatialFilter": {
                "filterType": "mbr",
                "lowerLeft": {"latitude": bbox[0], "longitude": bbox[1]},
                "upperRight": {"latitude": bbox[2], "longitude": bbox[3]}
            },
            "temporalFilter": {
                "startDate": start_date.strftime("%Y-%m-%d"),
                "endDate": end_date.strftime("%Y-%m-%d")
            },
            "filterType": "and",
            "customFilter": {
                "filterDefinitions": [
                    {
                        "filterId": "cc_land",  # Cloud cover land
                        "filterType": "value",
                        "comparison": "lessThan",
                        "value": cloud_cover
                    }
                ]
            },
            "maxResults": 100,
            "sessionToken": self.session_key
        }
        
        try:
            response = self.session.post(
                USGS_ENDPOINTS["search"],
                json=query,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            results = data.get("data", {}).get("results", [])
            logger.info(f"✅ Encontrados {len(results)} productos {dataset}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error en búsqueda: {e}")
            return []
    
    def get_download_urls(self, entity_id: str, dataset: str) -> List[str]:
        """Obtener URLs de descarga para un producto."""
        
        query = {
            "datasetName": dataset,
            "entityIds": [entity_id],
            "sessionToken": self.session_key
        }
        
        try:
            response = self.session.post(
                f"{USGS_API_BASE}/download-options",
                json=query,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            downloads = data.get("data", {}).get("downloadOptions", [])
            
            urls = [d.get("url") for d in downloads if d.get("url")]
            return urls
            
        except Exception as e:
            logger.error(f"❌ Error obteniendo URLs: {e}")
            return []


# ============================================================================
# NLCD Direct Download (No requiere USGS API)
# ============================================================================

class NLCDDownloader:
    """Descargador directo de NLCD 2021."""
    
    # URL oficial NLCD 2021
    NLCD_2021_URL = "https://www.mrlc.gov/geoserver/mrlc_display/NLCD_2021_Land_Cover_L48_20230630.zip"
    
    @staticmethod
    def download_nlcd(output_dir: str = "data/raw/nlcd/"):
        """
        Descargar NLCD 2021 directamente.
        
        Args:
            output_dir: Directorio de salida
        """
        import zipfile
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        zip_file = output_path / "nlcd_2021.zip"
        
        logger.info(f"Descargando NLCD 2021 ({NLCDDownloader.NLCD_2021_URL})...")
        
        try:
            # Descargar con reintentos
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = requests.get(
                        NLCDDownloader.NLCD_2021_URL,
                        stream=True,
                        timeout=30
                    )
                    response.raise_for_status()
                    
                    # Descargar en chunks
                    total_size = int(response.headers.get('content-length', 0))
                    downloaded = 0
                    
                    with open(zip_file, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=1024*1024):
                            if chunk:
                                f.write(chunk)
                                downloaded += len(chunk)
                                if total_size:
                                    pct = (downloaded / total_size) * 100
                                    print(f"\r  {pct:.1f}% ({downloaded/1024/1024:.1f} MB)", end='')
                    
                    print()  # Nueva línea
                    logger.info(f"✅ Descarga completada: {zip_file}")
                    
                    # Descomprimir
                    logger.info(f"Descomprimiendo NLCD...")
                    with zipfile.ZipFile(zip_file, 'r') as z:
                        z.extractall(output_path)
                    
                    logger.info(f"✅ NLCD 2021 listo en {output_path}")
                    return output_path
                    
                except requests.RequestException as e:
                    if attempt < max_retries - 1:
                        logger.warning(f"Intento {attempt+1} falló, reintentando...")
                        continue
                    else:
                        raise
        
        except Exception as e:
            logger.error(f"❌ Error descargando NLCD: {e}")
            raise


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Descargar datos USGS (NAIP, NLCD, Landsat)"
    )
    
    parser.add_argument(
        "--dataset",
        choices=["NAIP", "NLCD", "LANDSAT_8", "LANDSAT_9"],
        default="NAIP",
        help="Dataset a descargar"
    )
    
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("LAT_MIN", "LON_MIN", "LAT_MAX", "LON_MAX"),
        help="Bounding box: lat_min lon_min lat_max lon_max"
    )
    
    parser.add_argument(
        "--region",
        type=str,
        help="Región predefinida (california, texas, florida)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/",
        help="Directorio de salida"
    )
    
    parser.add_argument(
        "--username",
        type=str,
        help="Usuario USGS (o usar env var USGS_USERNAME)"
    )
    
    parser.add_argument(
        "--password",
        type=str,
        help="Contraseña USGS (o usar env var USGS_PASSWORD)"
    )
    
    parser.add_argument(
        "--year",
        type=int,
        default=2022,
        help="Año para NAIP"
    )
    
    parser.add_argument(
        "--cloud-cover",
        type=int,
        default=20,
        help="Cobertura nubosa máxima para Landsat (%)"
    )
    
    parser.add_argument(
        "--days-back",
        type=int,
        default=90,
        help="Días hacia atrás para Landsat"
    )
    
    args = parser.parse_args()
    
    # Credenciales
    username = args.username or os.getenv("USGS_USERNAME")
    password = args.password or os.getenv("USGS_PASSWORD")
    
    if not username or not password:
        logger.error(
            "❌ Credenciales USGS requeridas.\n"
            "   Usar: --username tu_usuario --password tu_pass\n"
            "   O: export USGS_USERNAME=... USGS_PASSWORD=..."
        )
        exit(1)
    
    # Resolver bbox
    regions = {
        "california": (32.5, -124.4, 42.0, -114.2),
        "texas": (25.8, -106.6, 36.5, -93.5),
        "florida": (24.3, -87.6, 30.7, -80.0),
    }
    
    bbox = args.bbox or regions.get(args.region)
    
    if not bbox:
        logger.error(
            "❌ Especificar --bbox o --region"
        )
        exit(1)
    
    logger.info(f"Bounding box: {bbox}")
    
    # NLCD no requiere credenciales
    if args.dataset == "NLCD":
        try:
            NLCDDownloader.download_nlcd(args.output)
        except Exception as e:
            logger.error(f"Error descargando NLCD: {e}")
            exit(1)
        return
    
    # Para otros datasets, usar USGS API
    try:
        client = USGSClient(username, password)
        
        if args.dataset == "NAIP":
            results = client.search_naip(bbox, year=args.year)
            
        elif args.dataset.startswith("LANDSAT"):
            results = client.search_landsat(
                bbox,
                dataset=args.dataset,
                cloud_cover=args.cloud_cover,
                days_back=args.days_back
            )
        
        if not results:
            logger.warning("❌ No se encontraron productos")
            return
        
        # Mostrar resultados
        logger.info("\n📋 Productos encontrados:")
        for i, result in enumerate(results[:5], 1):
            entity_id = result.get("entityId", "?")
            acquisition_date = result.get("acquisitionDate", "?")
            logger.info(f"  {i}. {entity_id} ({acquisition_date})")
        
        if len(results) > 5:
            logger.info(f"  ... y {len(results) - 5} más")
        
        logger.info("\n⚠️  Para descargar, usar USGS EarthExplorer web:")
        logger.info(f"   https://earthexplorer.usgs.gov/")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        exit(1)


if __name__ == "__main__":
    main()
