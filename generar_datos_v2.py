#!/usr/bin/env python
"""
Script de generacion de datos CORRECTO para HACK spectral unmixing.

Genera datos sinteticos con:
- NLCD: 300x300 @ 30m (etiquetas de cobertura terrestre)
- Sentinel-2: 900x900 @ 10m (11 bandas multiespectrales)
- NAIP: 3000x3000 @ 1m (fotografía aérea RGBI)

Cada "scene" tiene los tres tipos de datos georreferenciados con
el MISMO SISTEMA DE COORDENADAS (EPSG:4326).

Resoluciones:
- NLCD 300px @ 30m/px = 9 km x 9 km
- S2 900px @ 10m/px = 9 km x 9 km (MISMO)
- NAIP 3000px @ 1m/px = 3 km x 3 km (para evitar archivos gigantes)

Clases NLCD mapeadas:
- 11: Agua
- 21-24: Urbano (4 intensidades)
- 31: Suelo
- 41-43: Bosque (3 tipos)
- 51-52: Arbustos
- 71-74: Herbáceo/Pastos (4 tipos)
"""

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from pathlib import Path
import random

# Configuración
NUM_SCENES = 20
RANDOM_SEED = 42

# Crear carpetas si no existen
Path('data/raw/nlcd').mkdir(parents=True, exist_ok=True)
Path('data/raw/sentinel2').mkdir(parents=True, exist_ok=True)
Path('data/raw/naip').mkdir(parents=True, exist_ok=True)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

print("=" * 80)
print("REGENERACION DE DATOS - HACK Spectral Unmixing v2.0")
print("=" * 80)
print(f"\nParametros:")
print(f"  Num scenes: {NUM_SCENES}")
print(f"  NLCD: 300x300 @ 30m (9 km x 9 km)")
print(f"  Sentinel-2: 900x900 @ 10m (9 km x 9 km)")
print(f"  NAIP: 3000x3000 @ 1m (3 km x 3 km)")
print(f"\nGenerando datos variados...\n")

# Coordenadas base para las escenas
base_lon = -120.0
base_lat = 37.5

# Clases NLCD disponibles
nlcd_classes = {
    11: {"name": "Agua", "prob": 0.15},
    21: {"name": "Urbano Bajo", "prob": 0.05},
    22: {"name": "Urbano Medio", "prob": 0.05},
    23: {"name": "Urbano Alto", "prob": 0.05},
    24: {"name": "Urbano Muy Alto", "prob": 0.02},
    31: {"name": "Suelo", "prob": 0.05},
    41: {"name": "Bosque Caducifolio", "prob": 0.12},
    42: {"name": "Bosque Conifero", "prob": 0.12},
    43: {"name": "Bosque Mixto", "prob": 0.08},
    51: {"name": "Arbusto Bajo", "prob": 0.08},
    52: {"name": "Arbusto Alto", "prob": 0.12},
    71: {"name": "Pasto", "prob": 0.05},
    72: {"name": "Herbaceo", "prob": 0.03},
}

def generate_nlcd_scene(scene_num):
    """Genera una escena NLCD variada con distribucion realista."""
    print(f"  Generando NLCD scene {scene_num:02d}...", end=" ")
    
    width, height = 300, 300
    nlcd = np.zeros((height, width), dtype=np.uint8)
    
    # Crear clusters de clases (para que sea realista)
    # Dividir en bloques 3x3
    block_size = 100
    
    for by in range(0, height, block_size):
        for bx in range(0, width, block_size):
            # Seleccionar clase dominante para este bloque
            # Con variación entre scenes
            scene_offset = scene_num % 5
            
            if scene_offset == 0:  # Scene tipo: agua + bosque
                dominant_class = np.random.choice([11, 41, 42], p=[0.3, 0.4, 0.3])
            elif scene_offset == 1:  # Scene tipo: urbano + agua
                dominant_class = np.random.choice([21, 22, 23, 11], p=[0.3, 0.3, 0.2, 0.2])
            elif scene_offset == 2:  # Scene tipo: pastos + arbustos
                dominant_class = np.random.choice([71, 72, 51, 52], p=[0.3, 0.2, 0.25, 0.25])
            elif scene_offset == 3:  # Scene tipo: bosque mixto
                dominant_class = np.random.choice([41, 42, 43, 52], p=[0.3, 0.3, 0.2, 0.2])
            else:  # Scene tipo: suelo + agua
                dominant_class = np.random.choice([31, 11], p=[0.4, 0.6])
            
            # Llenar bloque con clase dominante + ruido
            by_end = min(by + block_size, height)
            bx_end = min(bx + block_size, width)
            
            block_data = np.full((by_end - by, bx_end - bx), dominant_class, dtype=np.uint8)
            
            # Agregar variación (10% de pixeles diferentes)
            if np.random.random() < 0.1:
                secondary_classes = [c for c in nlcd_classes.keys() if c != dominant_class]
                num_changes = int(block_data.size * 0.1)
                change_indices = np.random.choice(block_data.size, num_changes, replace=False)
                for idx in change_indices:
                    block_data.flat[idx] = np.random.choice(secondary_classes)
            
            nlcd[by:by_end, bx:bx_end] = block_data
    
    print(f"clases unicas: {len(np.unique(nlcd))}")
    return nlcd

def generate_sentinel2_scene(scene_num, width=900, height=900):
    """Genera escena Sentinel-2 con 11 bandas realistas."""
    print(f"  Generando Sentinel-2 scene {scene_num:02d}...", end=" ")
    
    # Crear datos con variacion por banda
    # Rango Sentinel-2 Level2A: 0-4095 (12 bits)
    s2_data = np.zeros((11, height, width), dtype=np.uint16)
    
    # Crear componentes de variacion
    texture_x = np.random.rand(height, width)
    texture_y = np.random.rand(height, width)
    
    # Crear gradiente espacial (simulando areas con diferente vegetacion)
    gradient = np.linspace(0, 1, height)[:, np.newaxis] + np.linspace(0, 1, width)[np.newaxis, :]
    gradient = gradient / 2
    
    # Bandas con valores tipicos
    # B1 (Coastal): bajo, para agua/areas oscuras
    s2_data[0] = np.uint16(1000 + 1500 * gradient + 500 * texture_x)
    
    # B2 (Blue): bajo en vegetacion, alto en agua/urbano
    s2_data[1] = np.uint16(1200 + 1800 * (1 - gradient) + 600 * texture_y)
    
    # B3 (Green): similar a Blue
    s2_data[2] = np.uint16(1500 + 1500 * (1 - gradient) + 500 * texture_x)
    
    # B4 (Red): bajo en vegetacion, alto en suelo/urbano
    s2_data[3] = np.uint16(800 + 2000 * (1 - gradient) + 400 * texture_y)
    
    # B5-B7 (Vegetation Edge): aumentan con vegetacion
    s2_data[4] = np.uint16(2000 + 1500 * gradient + 500 * texture_x)
    s2_data[5] = np.uint16(2200 + 1500 * gradient + 600 * texture_y)
    s2_data[6] = np.uint16(2000 + 2000 * gradient + 800 * texture_x)
    
    # B8 (NIR): MUY ALTO en vegetacion (reflectancia infrarroja)
    s2_data[7] = np.uint16(2500 + 3000 * gradient + 600 * texture_y)
    
    # B8A (Vegetation Edge): similar a B8
    s2_data[8] = np.uint16(2200 + 2500 * gradient + 500 * texture_x)
    
    # B11, B12 (SWIR): bajo generalmente
    s2_data[9] = np.uint16(800 + 1500 * gradient + 400 * texture_y)
    s2_data[10] = np.uint16(600 + 1200 * gradient + 300 * texture_x)
    
    # Asegurar que estan en rango [0, 4095]
    s2_data = np.clip(s2_data, 0, 4095)
    
    print(f"bandas: 11, rango: [{s2_data.min()}, {s2_data.max()}]")
    return s2_data

def generate_naip_scene(scene_num, width=3000, height=3000):
    """Genera escena NAIP con 4 bandas (RGBI)."""
    print(f"  Generando NAIP scene {scene_num:02d}...", end=" ")
    
    naip_data = np.zeros((4, height, width), dtype=np.uint8)
    
    # Crear texturas para variacion realista
    texture1 = np.random.rand(height, width)
    texture2 = np.random.rand(height, width)
    
    # Crear gradiente
    gradient = np.linspace(0, 1, height)[:, np.newaxis] + np.linspace(0, 1, width)[np.newaxis, :]
    gradient = gradient / 2
    
    # R (Red): varia entre 80 y 200
    naip_data[0] = np.uint8(100 + 80 * gradient + 30 * texture1)
    
    # G (Green): varia entre 100 y 220
    naip_data[1] = np.uint8(130 + 80 * gradient + 30 * texture2)
    
    # B (Blue): varia entre 80 y 180
    naip_data[2] = np.uint8(100 + 60 * gradient + 25 * texture1)
    
    # I (Infrarrojo): MUY ALTO en areas verdes
    naip_data[3] = np.uint8(150 + 100 * gradient + 40 * texture2)
    
    print(f"bandas: 4, rango: [{naip_data.min()}, {naip_data.max()}]")
    return naip_data

def save_geotiff(data, filepath, bounds, crs="EPSG:4326"):
    """Guarda array como GeoTIFF con georeferenciacion."""
    # data shape: (bands, height, width) o (height, width)
    if len(data.shape) == 2:
        data = data[np.newaxis, :, :]
    
    bands, height, width = data.shape
    
    # Crear transform (georeferenciacion)
    left, bottom, right, top = bounds
    transform = from_bounds(left, bottom, right, top, width, height)
    
    # Guardar
    with rasterio.open(
        filepath,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=bands,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        compress='lzw'
    ) as dst:
        for band in range(bands):
            dst.write(data[band], band + 1)

# Generar escenas
print("\nGenerando escenas...\n")

for scene_num in range(NUM_SCENES):
    print(f"[Scene {scene_num:02d}]")
    
    # Calcular bounds (9 km x 9 km)
    # NLCD/S2 tienen mismo extent
    lon = base_lon - (scene_num % 10) * 0.1  # espaciar horizontalmente
    lat = base_lat - (scene_num // 10) * 0.1  # espaciar verticalmente
    
    nlcd_bounds = (lon, lat, lon + 0.081, lat + 0.081)  # ~9 km en lat/lon
    s2_bounds = nlcd_bounds  # MISMO
    naip_bounds = (lon, lat, lon + 0.027, lat + 0.027)  # ~3 km (10x más pequeño)
    
    # Generar datos
    nlcd = generate_nlcd_scene(scene_num)
    s2 = generate_sentinel2_scene(scene_num)
    naip = generate_naip_scene(scene_num)
    
    # Guardar
    save_geotiff(nlcd, f"data/raw/nlcd/NLCD_2021_scene_{scene_num:02d}.tif", nlcd_bounds)
    save_geotiff(s2, f"data/raw/sentinel2/S2_L2A_scene_{scene_num:02d}.tif", s2_bounds)
    save_geotiff(naip, f"data/raw/naip/NAIP_scene_{scene_num:02d}.tif", naip_bounds)
    
    print()

print("\n" + "=" * 80)
print("GENERACION COMPLETADA")
print("=" * 80)
print(f"\nDatos generados:")
print(f"  - {NUM_SCENES} escenas NLCD (300x300 @ 30m)")
print(f"  - {NUM_SCENES} escenas Sentinel-2 (900x900 @ 10m, 11 bandas)")
print(f"  - {NUM_SCENES} escenas NAIP (3000x3000 @ 1m, 4 bandas)")
print(f"\nCaracterísticas:")
print(f"  - Todos los datos están en EPSG:4326 (WGS84)")
print(f"  - NLCD y S2 tienen el MISMO EXTENT (9 km x 9 km)")
print(f"  - NAIP cubre 3 km x 3 km (central)")
print(f"  - Datos variados entre escenas")
print(f"  - Valores realistas en rangos correctos")
print(f"\nProximo paso: Ejecutar scripts/prepare_dataset.py")
