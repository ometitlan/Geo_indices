#!/usr/bin/env python
"""
Preparación automática de dataset HACK desde múltiples escenas.

Procesa todas las escenas en data/raw/ y extrae bags.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List
import sys

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:
    print("Error: rasterio no instalado")
    sys.exit(1)

print("=" * 80)
print("PREPARACION DE DATASET - Extrayendo Bags de Escenas")
print("=" * 80)

# Configuración
DATA_DIR = Path('data/raw')
OUTPUT_DIR = Path('data/processed')
PATCH_SIZE = 32
MIN_ENTROPY = 0.3
NUM_CLASSES = 4

# Crear directorio de salida
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Mapeo NLCD → 4 clases
NLCD_MAPPING = {
    # Vegetación (0)
    41: 0, 42: 0, 43: 0,  # Bosque
    51: 0, 52: 0,          # Arbustos
    71: 0, 72: 0, 73: 0, 74: 0,  # Pastos/herbáceo
    # Suelo (1)
    31: 1,
    # Agua (2)
    11: 2,
    # Urbano (3)
    21: 3, 22: 3, 23: 3, 24: 3,
}

def entropy(proportions: np.ndarray) -> float:
    """Calcula entropía de proporciones."""
    p = proportions[proportions > 0]
    return -np.sum(p * np.log(p + 1e-10))

def map_nlcd_to_class(nlcd_value: int) -> int:
    """Mapea código NLCD a clase (0-3) o -1 si ignora."""
    return NLCD_MAPPING.get(nlcd_value, -1)

def extract_bags_from_scene(
    nlcd_path: Path,
    s2_path: Path,
    naip_path: Path,
    scene_id: int
) -> tuple:
    """
    Extrae bags de una escena.
    
    Returns:
        (bags, proportions) donde:
        - bags: lista de arrays (n_patches, 4, 32, 32)
        - proportions: lista de arrays (4,) de proporciones
    """
    print(f"\n[Scene {scene_id:02d}] Procesando...", end=" ")
    
    with rasterio.open(nlcd_path) as src_nlcd:
        with rasterio.open(s2_path) as src_s2:
            with rasterio.open(naip_path) as src_naip:
                
                nlcd_data = src_nlcd.read(1)  # (300, 300)
                s2_data = src_s2.read()       # (11, 900, 900)
                naip_data = src_naip.read()   # (4, 3000, 3000)
                
                # Normalizar Sentinel-2 a [0, 1]
                s2_data = s2_data.astype(np.float32) / 4095.0
                
                # Normalizar NAIP a [0, 1]
                naip_data = naip_data.astype(np.float32) / 255.0
                
                bags = []
                props_list = []
                
                # Procesar cada píxel de Sentinel-2 como un bag
                # S2 es 900x900, NAIP es 3000x3000
                # Relación: 1 píxel S2 = 10×10 píxeles NAIP
                
                num_bags = 0
                num_filtered = 0
                
                for i in range(s2_data.shape[1]):  # altura
                    for j in range(s2_data.shape[2]):  # ancho
                        
                        # Calcular ventana NAIP correspondiente
                        # i_naip = i * 3 (porque 900x900 vs 3000x3000)
                        i_naip = i * (naip_data.shape[1] // s2_data.shape[1])
                        j_naip = j * (naip_data.shape[2] // s2_data.shape[2])
                        
                        # Extraer patches NAIP 32x32
                        naip_patch = naip_data[
                            :,
                            i_naip:i_naip+PATCH_SIZE,
                            j_naip:j_naip+PATCH_SIZE
                        ]
                        
                        # Saltar si no hay patch completo
                        if naip_patch.shape[1] < PATCH_SIZE or naip_patch.shape[2] < PATCH_SIZE:
                            continue
                        
                        # Calcular proporciones desde NLCD
                        # NLCD es 300x300, S2 es 900x900
                        # Relación: 1 píxel NLCD = 3 píxeles S2
                        i_nlcd = i // 3
                        j_nlcd = j // 3
                        
                        # Tomar ventana 3x3 de NLCD para mejor estimación
                        window_size = 3
                        i_start = max(0, i_nlcd - window_size//2)
                        i_end = min(nlcd_data.shape[0], i_start + window_size)
                        j_start = max(0, j_nlcd - window_size//2)
                        j_end = min(nlcd_data.shape[1], j_start + window_size)
                        
                        nlcd_window = nlcd_data[i_start:i_end, j_start:j_end]
                        
                        # Mapear y contar clases
                        counts = np.zeros(NUM_CLASSES)
                        for nlcd_val in nlcd_window.flat:
                            cls = map_nlcd_to_class(int(nlcd_val))
                            if cls >= 0:
                                counts[cls] += 1
                        
                        # Calcular proporciones
                        total = counts.sum()
                        if total == 0:
                            continue
                        
                        proportions = counts / total
                        
                        # Filtrar por entropía mínima
                        ent = entropy(proportions)
                        if ent < MIN_ENTROPY:
                            num_filtered += 1
                            continue
                        
                        # Guardar bag
                        bags.append(naip_patch)
                        props_list.append(proportions)
                        num_bags += 1
                
                print(f"✓ {num_bags} bags válidos (filtrados: {num_filtered})")
                
                return bags, props_list

# Procesar todas las escenas
all_bags = []
all_props = []
scene_ids = []

nlcd_files = sorted(DATA_DIR.glob('nlcd/NLCD_2021_scene_*.tif'))
s2_files = sorted(DATA_DIR.glob('sentinel2/S2_L2A_scene_*.tif'))
naip_files = sorted(DATA_DIR.glob('naip/NAIP_scene_*.tif'))

print(f"\nEncontradas {len(nlcd_files)} escenas")
print(f"Extrayendo bags con filtro entropía > {MIN_ENTROPY}...\n")

for scene_id, (nlcd_f, s2_f, naip_f) in enumerate(zip(nlcd_files, s2_files, naip_files)):
    bags, props = extract_bags_from_scene(nlcd_f, s2_f, naip_f, scene_id)
    all_bags.extend(bags)
    all_props.extend(props)
    scene_ids.extend([scene_id] * len(bags))

print(f"\n" + "=" * 80)
print(f"Total bags extraídos: {len(all_bags)}")
print(f"Shape de cada bag: {all_bags[0].shape if all_bags else 'N/A'}")

# Crear splits
all_bags = np.array(all_bags)
all_props = np.array(all_props)
scene_ids = np.array(scene_ids)

num_bags = len(all_bags)
n_train = int(num_bags * 0.7)
n_val = int(num_bags * 0.15)

indices = np.random.permutation(num_bags)
train_idx = indices[:n_train]
val_idx = indices[n_train:n_train+n_val]
test_idx = indices[n_train+n_val:]

# Guardar
print(f"\nGuardando datasets...")
np.savez(
    OUTPUT_DIR / 'bags_train.npz',
    bags=all_bags[train_idx],
    proportions=all_props[train_idx],
    scene_ids=scene_ids[train_idx]
)
print(f"  ✓ bags_train.npz: {len(train_idx)} bags")

np.savez(
    OUTPUT_DIR / 'bags_val.npz',
    bags=all_bags[val_idx],
    proportions=all_props[val_idx],
    scene_ids=scene_ids[val_idx]
)
print(f"  ✓ bags_val.npz: {len(val_idx)} bags")

np.savez(
    OUTPUT_DIR / 'bags_test.npz',
    bags=all_bags[test_idx],
    proportions=all_props[test_idx],
    scene_ids=scene_ids[test_idx]
)
print(f"  ✓ bags_test.npz: {len(test_idx)} bags")

# Guardar metadatos
metadata = {
    'num_bags': int(num_bags),
    'num_train': int(len(train_idx)),
    'num_val': int(len(val_idx)),
    'num_test': int(len(test_idx)),
    'patch_size': PATCH_SIZE,
    'num_classes': NUM_CLASSES,
    'classes': ['Vegetacion', 'Suelo', 'Agua', 'Urbano'],
    'min_entropy_filter': MIN_ENTROPY,
}

with open(OUTPUT_DIR / 'metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"  ✓ metadata.json")

print(f"\n" + "=" * 80)
print(f"DATASET PREPARADO")
print(f"=" * 80)
print(f"\nEstadísticas:")
print(f"  Train: {len(train_idx)} bags (70%)")
print(f"  Val:   {len(val_idx)} bags (15%)")
print(f"  Test:  {len(test_idx)} bags (15%)")
print(f"  Total: {num_bags} bags")
print(f"\nDirectorio: {OUTPUT_DIR}")
print(f"\nSiguiente paso: python scripts/train.py")
