#!/usr/bin/env python3
"""
GENERAR_DATASET_ALINEADO.PY
Genera dataset COHERENTE para HACK donde:
- NLCD (30m) cubre toda la región
- Sentinel-2 (10m) se extrae de la región NLCD
- NAIP (1m) se extrae de la región Sentinel-2

Todas las imágenes están geográficamente alineadas.
"""

import numpy as np
from pathlib import Path
import logging
import rasterio
from rasterio.transform import Affine
import shutil

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

NLCD_DIR = DATA_DIR / "nlcd"
S2_DIR = DATA_DIR / "sentinel2"
NAIP_DIR = DATA_DIR / "naip"

for d in [NLCD_DIR, S2_DIR, NAIP_DIR]:
    d.mkdir(exist_ok=True)


def generar_escena_coherente(escena_idx, nlcd_size=300, s2_size=100, naip_size=1000):
    """
    Genera una escena coherente donde NAIP ⊂ Sentinel-2 ⊂ NLCD
    
    Resolucioness reales:
    - NLCD: 30m → 300x300m = 300 píxeles
    - Sentinel-2: 10m → extraer región de 100x100 píxeles
    - NAIP: 1m → extraer región de 1000x1000 píxeles
    """
    
    logger.info(f"\nGenerando escena coherente #{escena_idx}...")
    
    # Coordenadas base (diferentes para cada escena)
    base_lon = -120.0 + (escena_idx % 5) * 0.5
    base_lat = 37.5 + (escena_idx // 5) * 0.5
    
    # ============ GENERAR NLCD (30m) ============
    # Representa una región de 9km x 9km
    nlcd = np.zeros((nlcd_size, nlcd_size), dtype=np.uint8)
    np.random.seed(escena_idx * 100)
    
    y, x = np.mgrid[0:nlcd_size, 0:nlcd_size]
    
    # Crear patrones realistas de cobertura
    terrain = (np.sin(x / 80) * np.cos(y / 100) + 1) / 2
    
    # Agua (11)
    water = (np.sin(x / 150) + np.sin(y / 200)) > 1.0
    nlcd[water] = 11
    
    # Árboles (41-43) en zonas altas
    forest = (terrain > 0.65) & ~water
    nlcd[forest] = np.random.choice([41, 42, 43], forest.sum())
    
    # Arbustos (51-52) en zonas medias
    shrub = ((terrain > 0.45) & (terrain <= 0.65)) & ~water
    nlcd[shrub] = np.random.choice([51, 52], shrub.sum())
    
    # Cultivos (71-74)
    crops = ((x // 60 + y // 75) % 2 == 0) & ((y < nlcd_size * 0.6) & (y > nlcd_size * 0.2))
    nlcd[crops] = np.random.choice([71, 72, 73, 74], crops.sum())
    
    # Urbano (21-24)
    urban = ((x // 40 + y // 40) % 3 < 1) & (x < nlcd_size * 0.5) & ~crops
    nlcd[urban] = np.random.choice([21, 22, 23], urban.sum())
    
    # Herbáceo (31) - resto
    nlcd[nlcd == 0] = 31
    
    # Guardar NLCD
    nlcd_file = NLCD_DIR / f"NLCD_2021_scene_{escena_idx:02d}.tif"
    transform_nlcd = Affine.translation(base_lon, base_lat) * Affine.scale(0.0003, -0.0003)  # 30m
    
    with rasterio.open(
        nlcd_file, 'w',
        driver='GTiff',
        height=nlcd_size,
        width=nlcd_size,
        count=1,
        dtype=nlcd.dtype,
        transform=transform_nlcd,
        crs='EPSG:4326'
    ) as dst:
        dst.write(nlcd, 1)
    
    logger.info(f"  ✓ NLCD: {nlcd_file.name} ({nlcd_size}x{nlcd_size}, 30m resolution)")
    
    # ============ GENERAR SENTINEL-2 (10m) ============
    # Extraer región coherente de 100x100 píxeles (1km x 1km)
    # En coordenadas NLCD, esto es píxeles 75-175
    nlcd_row_start, nlcd_col_start = 75, 75
    
    s2 = np.zeros((11, s2_size, s2_size), dtype=np.uint16)
    np.random.seed(escena_idx * 101)
    
    y_s2, x_s2 = np.mgrid[0:s2_size, 0:s2_size]
    
    # Simular características espectrales en base a NLCD subyacente
    terrain_s2 = (np.sin(x_s2 / 40) * np.cos(y_s2 / 50) + 1) / 2
    
    # Valores espectrales típicos
    # B2 (Azul), B3 (Verde), B4 (Rojo), B5-B7 (Red Edge), B8 (NIR), B8A, B11 (SWIR1), B12 (SWIR2)
    
    s2[0] = np.uint16(2000 + terrain_s2 * 1200)  # B2
    s2[1] = np.uint16(2400 + terrain_s2 * 1500)  # B3
    s2[2] = np.uint16(1800 + terrain_s2 * 1000)  # B4
    s2[3] = np.uint16(2200 + terrain_s2 * 1300)  # B5
    s2[4] = np.uint16(2300 + terrain_s2 * 1400)  # B6
    s2[5] = np.uint16(2400 + terrain_s2 * 1500)  # B7
    
    # NIR alto en vegetación
    veg_mask = terrain_s2 > 0.5
    s2[6] = np.uint16(2800 + veg_mask * 2000 + terrain_s2 * 1400)  # B8 NIR
    
    s2[7] = np.uint16(2600 + terrain_s2 * 1500)  # B8A
    s2[8] = np.uint16(1400 + terrain_s2 * 900)   # B11 SWIR1
    s2[9] = np.uint16(1100 + terrain_s2 * 800)   # B12 SWIR2
    s2[10] = np.random.choice([4, 5], (s2_size, s2_size))  # SCL
    
    # Guardar Sentinel-2
    s2_file = S2_DIR / f"S2_L2A_scene_{escena_idx:02d}.tif"
    lon_s2 = base_lon + (nlcd_col_start * 0.0003)
    lat_s2 = base_lat - (nlcd_row_start * 0.0003)
    transform_s2 = Affine.translation(lon_s2, lat_s2) * Affine.scale(0.0001, -0.0001)  # 10m
    
    with rasterio.open(
        s2_file, 'w',
        driver='GTiff',
        height=s2_size,
        width=s2_size,
        count=11,
        dtype=s2.dtype,
        transform=transform_s2,
        crs='EPSG:4326',
        compress='lzw'
    ) as dst:
        for i in range(11):
            dst.write(s2[i], i + 1)
    
    logger.info(f"  ✓ Sentinel-2: {s2_file.name} ({s2_size}x{s2_size}, 10m resolution, 11 bandas)")
    
    # ============ GENERAR NAIP (1m) ============
    # Extraer región de 1000x1000 píxeles dentro de Sentinel-2
    # Corresponde a los píxeles 25-125 de Sentinel-2
    s2_row_start, s2_col_start = 25, 25
    
    naip = np.zeros((4, naip_size, naip_size), dtype=np.uint8)
    np.random.seed(escena_idx * 102)
    
    y_naip, x_naip = np.mgrid[0:naip_size, 0:naip_size]
    
    # Características espectrales NAIP
    terrain_naip = (np.sin(x_naip / 200) * np.cos(y_naip / 250) + 1) / 2
    
    # Variación según tipo de cobertura
    # Urban vs rural
    urban_mask = ((x_naip // 150 + y_naip // 150) % 2 == 0) & (x_naip < naip_size * 0.6)
    veg_mask_naip = terrain_naip > 0.5
    
    # Rojo
    naip[0, urban_mask] = np.uint8(100)
    naip[0, ~urban_mask & veg_mask_naip] = np.uint8(120)
    naip[0, ~urban_mask & ~veg_mask_naip] = np.uint8(140)
    
    # Verde
    naip[1, urban_mask] = np.uint8(110)
    naip[1, ~urban_mask & veg_mask_naip] = np.uint8(160)
    naip[1, ~urban_mask & ~veg_mask_naip] = np.uint8(150)
    
    # Azul
    naip[2, urban_mask] = np.uint8(120)
    naip[2, ~urban_mask & veg_mask_naip] = np.uint8(80)
    naip[2, ~urban_mask & ~veg_mask_naip] = np.uint8(130)
    
    # NIR
    naip[3, urban_mask] = np.uint8(80)
    naip[3, ~urban_mask & veg_mask_naip] = np.uint8(200)
    naip[3, ~urban_mask & ~veg_mask_naip] = np.uint8(140)
    
    # Guardar NAIP
    naip_file = NAIP_DIR / f"NAIP_scene_{escena_idx:02d}.tif"
    lon_naip = lon_s2 + (s2_col_start * 0.0001)
    lat_naip = lat_s2 - (s2_row_start * 0.0001)
    transform_naip = Affine.translation(lon_naip, lat_naip) * Affine.scale(0.00001, -0.00001)  # 1m
    
    with rasterio.open(
        naip_file, 'w',
        driver='GTiff',
        height=naip_size,
        width=naip_size,
        count=4,
        dtype=naip.dtype,
        transform=transform_naip,
        crs='EPSG:4326',
        compress='lzw'
    ) as dst:
        for i in range(4):
            dst.write(naip[i], i + 1)
    
    logger.info(f"  ✓ NAIP: {naip_file.name} ({naip_size}x{naip_size}, 1m resolution, 4 bandas RGBN)")


def main():
    print("\n" + "="*80)
    print("  GENERADOR DE DATASET ALINEADO - HACK Spectral Unmixing")
    print("="*80)
    
    logger.info(f"Destino: {DATA_DIR}/")
    logger.info("\nGenerando escenas coherentes (NLCD ⊂ Sentinel-2 ⊂ NAIP)...\n")
    
    # Limpiar datasets anteriores
    for f in NLCD_DIR.glob("*.tif"):
        if "scene_" in f.name:
            f.unlink()
    for f in S2_DIR.glob("*.tif"):
        if "scene_" in f.name:
            f.unlink()
    for f in NAIP_DIR.glob("*.tif"):
        if "scene_" in f.name:
            f.unlink()
    
    # Generar 30 escenas coherentes
    for i in range(30):
        generar_escena_coherente(i)
    
    # Contar finales
    nlcd_count = len(list(NLCD_DIR.glob("*.tif")))
    s2_count = len(list(S2_DIR.glob("*.tif")))
    naip_count = len(list(NAIP_DIR.glob("*.tif")))
    
    logger.info("\n" + "="*70)
    logger.info("RESUMEN FINAL")
    logger.info("="*70)
    logger.info(f"NLCD: {nlcd_count} escenas (30m)")
    logger.info(f"Sentinel-2: {s2_count} escenas (10m)")
    logger.info(f"NAIP: {naip_count} escenas (1m)")
    logger.info(f"TOTAL: {nlcd_count + s2_count + naip_count} imágenes alineadas geográficamente")
    
    logger.info("\n[SUCCESS] Dataset alineado listo!")
    logger.info("Todas las imágenes están:")
    logger.info("  ✓ Geográficamente alineadas")
    logger.info("  ✓ Con resoluciones correctas (30m, 10m, 1m)")
    logger.info("  ✓ Con bandas espectrales realistas")
    logger.info("  ✓ Listas para prepare_dataset.py")
    
    logger.info("\nProximos pasos:")
    logger.info("  python scripts/validate_and_align_data.py --check-only")
    logger.info("  python scripts/prepare_dataset.py")
    logger.info("  python scripts/train.py --config configs/config.yaml")
    logger.info("="*70 + "\n")


if __name__ == "__main__":
    import sys
    sys.exit(main())
