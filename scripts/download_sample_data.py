#!/usr/bin/env python3
"""
Descarga de Datos de Ejemplo - Sistema HACK
============================================

Descarga datos satelitales de prueba usando APIs públicas.

Opciones:
1. USGS API (Landsat, NAIP)
2. Planetary Computer (Microsoft) - Sentinel-2, NAIP
3. OpenAerialMap (imágenes aéreas)

Uso:
    # Descargar muestra pequeña de Planetary Computer
    python scripts/download_sample_data.py --source planetary --region california --output data/raw/

    # Descargar NAIP desde USGS
    python scripts/download_sample_data.py --source usgs --region texas --output data/raw/
"""

import argparse
import os
import sys
from pathlib import Path
import json
import urllib.request
import zipfile

import numpy as np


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
# Microsoft Planetary Computer
# ============================================================================

def download_from_planetary_computer(region_bbox, output_dir, max_cloud=20):
    """
    Descarga datos de Microsoft Planetary Computer.
    Requiere: pip install pystac-client planetary-computer rasterio
    """
    try:
        import pystac_client
        import planetary_computer
        import rasterio
        from rasterio.merge import merge
        from rasterio.mask import mask
        from shapely.geometry import box
    except ImportError:
        print("Installing required packages...")
        os.system("pip install pystac-client planetary-computer rasterio shapely")
        import pystac_client
        import planetary_computer
        import rasterio
        from rasterio.merge import merge
        from rasterio.mask import mask
        from shapely.geometry import box
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace
    )
    
    bbox = region_bbox
    geometry = box(*bbox)
    
    print(f"\nSearching for Sentinel-2 data...")
    
    # Buscar Sentinel-2
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime="2023-06-01/2023-09-30",
        query={"eo:cloud_cover": {"lt": max_cloud}}
    )
    
    items = list(search.items())
    print(f"Found {len(items)} Sentinel-2 scenes")
    
    if items:
        # Tomar la escena con menos nubes
        best_item = min(items, key=lambda x: x.properties.get('eo:cloud_cover', 100))
        print(f"Using scene: {best_item.id} (cloud cover: {best_item.properties.get('eo:cloud_cover', 'N/A')}%)")
        
        # Descargar bandas RGB + NIR
        bands = ['B02', 'B03', 'B04', 'B08']  # Blue, Green, Red, NIR
        
        output_path = output_dir / 'sentinel2_sample.tif'
        
        band_data = []
        for band in bands:
            print(f"  Downloading {band}...")
            href = best_item.assets[band].href
            
            with rasterio.open(href) as src:
                # Recortar a bbox
                out_image, out_transform = mask(src, [geometry], crop=True)
                band_data.append(out_image[0])
                profile = src.profile.copy()
        
        # Guardar como GeoTIFF multicapa
        band_data = np.stack(band_data)
        profile.update(
            count=4,
            height=band_data.shape[1],
            width=band_data.shape[2],
            transform=out_transform
        )
        
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(band_data)
        
        print(f"  Saved: {output_path}")
    
    # Buscar NAIP
    print(f"\nSearching for NAIP data...")
    
    search = catalog.search(
        collections=["naip"],
        bbox=bbox,
        datetime="2020-01-01/2023-12-31"
    )
    
    naip_items = list(search.items())
    print(f"Found {len(naip_items)} NAIP tiles")
    
    if naip_items:
        # Tomar el más reciente
        best_naip = max(naip_items, key=lambda x: x.datetime or x.properties.get('datetime', ''))
        print(f"Using NAIP tile: {best_naip.id}")
        
        output_path = output_dir / 'naip_sample.tif'
        
        href = best_naip.assets['image'].href
        
        with rasterio.open(href) as src:
            out_image, out_transform = mask(src, [geometry], crop=True)
            profile = src.profile.copy()
        
        profile.update(
            height=out_image.shape[1],
            width=out_image.shape[2],
            transform=out_transform
        )
        
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(out_image)
        
        print(f"  Saved: {output_path}")
    
    return True


# ============================================================================
# Datos Sintéticos (para pruebas sin descarga)
# ============================================================================

def generate_synthetic_geotiff(output_dir, size=(512, 512)):
    """
    Genera GeoTIFF sintético para pruebas.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        import rasterio
        from rasterio.transform import from_bounds
    except ImportError:
        print("rasterio not available. Saving as numpy instead.")
        # Generar datos sintéticos sin georreferencia
        h, w = size
        
        # Crear imagen con patrones de diferentes clases
        img = np.zeros((4, h, w), dtype=np.float32)
        
        # Vegetación (verde) - cuadrante superior izquierdo
        img[:, :h//2, :w//2] = [[0.1], [0.4], [0.2], [0.7]]
        
        # Suelo (marrón) - cuadrante superior derecho
        img[:, :h//2, w//2:] = [[0.4], [0.3], [0.2], [0.4]]
        
        # Agua (azul) - cuadrante inferior izquierdo
        img[:, h//2:, :w//2] = [[0.1], [0.15], [0.5], [0.2]]
        
        # Urbano (gris) - cuadrante inferior derecho
        img[:, h//2:, w//2:] = [[0.4], [0.4], [0.4], [0.3]]
        
        # Agregar ruido
        img += np.random.randn(*img.shape).astype(np.float32) * 0.05
        img = np.clip(img, 0, 1)
        
        output_path = output_dir / 'synthetic_sample.npy'
        np.save(output_path, img)
        print(f"Saved synthetic data: {output_path}")
        return True
    
    h, w = size
    
    # Crear imagen con patrones de diferentes clases
    img = np.zeros((4, h, w), dtype=np.float32)
    
    # Vegetación (verde) - cuadrante superior izquierdo
    img[0, :h//2, :w//2] = 0.1  # R
    img[1, :h//2, :w//2] = 0.4  # G
    img[2, :h//2, :w//2] = 0.2  # B
    img[3, :h//2, :w//2] = 0.7  # NIR
    
    # Suelo (marrón) - cuadrante superior derecho
    img[0, :h//2, w//2:] = 0.4
    img[1, :h//2, w//2:] = 0.3
    img[2, :h//2, w//2:] = 0.2
    img[3, :h//2, w//2:] = 0.4
    
    # Agua (azul) - cuadrante inferior izquierdo
    img[0, h//2:, :w//2] = 0.1
    img[1, h//2:, :w//2] = 0.15
    img[2, h//2:, :w//2] = 0.5
    img[3, h//2:, :w//2] = 0.2
    
    # Urbano (gris) - cuadrante inferior derecho
    img[0, h//2:, w//2:] = 0.4
    img[1, h//2:, w//2:] = 0.4
    img[2, h//2:, w//2:] = 0.4
    img[3, h//2:, w//2:] = 0.3
    
    # Agregar ruido y transiciones
    noise = np.random.randn(*img.shape).astype(np.float32) * 0.05
    img = np.clip(img + noise, 0, 1)
    
    # Crear transformación geográfica ficticia
    bounds = [-121.3, 37.7, -121.2, 37.8]  # bbox ficticio
    transform = from_bounds(*bounds, w, h)
    
    output_path = output_dir / 'synthetic_sample.tif'
    
    profile = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'width': w,
        'height': h,
        'count': 4,
        'crs': 'EPSG:4326',
        'transform': transform
    }
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(img)
    
    print(f"Saved: {output_path}")
    
    # Crear etiquetas NLCD sintéticas
    nlcd = np.zeros((h, w), dtype=np.uint8)
    nlcd[:h//2, :w//2] = 0  # Vegetación
    nlcd[:h//2, w//2:] = 1  # Suelo
    nlcd[h//2:, :w//2] = 2  # Agua
    nlcd[h//2:, w//2:] = 3  # Urbano
    
    nlcd_path = output_dir / 'synthetic_nlcd.tif'
    
    profile.update(count=1, dtype='uint8')
    with rasterio.open(nlcd_path, 'w', **profile) as dst:
        dst.write(nlcd, 1)
    
    print(f"Saved: {nlcd_path}")
    
    return True


# ============================================================================
# Descargar Datasets Públicos de Ejemplo
# ============================================================================

def download_public_datasets(output_dir):
    """
    Descarga datasets públicos pequeños para pruebas.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = [
        {
            'name': 'EuroSAT',
            'url': 'https://madm.dfki.de/files/sentinel/EuroSATallBands.zip',
            'description': 'Sentinel-2 land cover classification dataset'
        },
        {
            'name': 'UC Merced',
            'url': 'http://weegee.vision.ucmerced.edu/datasets/UCMerced_LandUse.zip',
            'description': 'Aerial imagery land use dataset'
        }
    ]
    
    print("Available public datasets:")
    for i, ds in enumerate(datasets):
        print(f"  {i+1}. {ds['name']}: {ds['description']}")
    
    print("\nNote: These datasets may be large (100MB+).")
    print("For quick testing, use --source synthetic instead.")
    
    return True


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Download sample data for HACK System')
    
    parser.add_argument('--source', type=str, required=True,
                        choices=['planetary', 'synthetic', 'list'],
                        help='Data source: planetary (Microsoft), synthetic (generated), list (show available)')
    parser.add_argument('--region', type=str, default='small_test',
                        choices=list(REGIONS.keys()),
                        help='Region to download (default: small_test)')
    parser.add_argument('--output', type=str, default='data/raw/',
                        help='Output directory (default: data/raw/)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("HACK System - Data Downloader")
    print("=" * 60)
    
    if args.source == 'list':
        print("\nAvailable regions:")
        for name, info in REGIONS.items():
            print(f"\n  {name}:")
            print(f"    Location: {info['name']}")
            print(f"    Description: {info['description']}")
            print(f"    Bbox: {info['bbox']}")
        return
    
    region = REGIONS[args.region]
    print(f"\nRegion: {region['name']}")
    print(f"Description: {region['description']}")
    print(f"Bbox: {region['bbox']}")
    print(f"Output: {args.output}")
    
    if args.source == 'synthetic':
        print("\nGenerating synthetic data...")
        generate_synthetic_geotiff(args.output)
        print("\n✓ Done! Use this data with:")
        print(f"  python scripts/prepare_dataset.py --synthetic --output data/processed/")
        
    elif args.source == 'planetary':
        print("\nDownloading from Microsoft Planetary Computer...")
        print("(This requires internet connection and may take a few minutes)")
        
        try:
            download_from_planetary_computer(region['bbox'], args.output)
            print("\n✓ Done! Process the data with:")
            print(f"  python scripts/prepare_dataset.py --naip {args.output}/naip_sample.tif \\")
            print(f"      --nlcd {args.output}/nlcd_sample.tif --output data/processed/")
        except Exception as e:
            print(f"\n✗ Error downloading from Planetary Computer: {e}")
            print("\nFalling back to synthetic data...")
            generate_synthetic_geotiff(args.output)


if __name__ == '__main__':
    main()
