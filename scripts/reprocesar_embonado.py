# -*- coding: utf-8 -*-
"""
reprocesar_embonado.py  --  NAIP-first, 224x224, area-weighted NLCD
===================================================================
Flujo:
  1. Recorrer tiles NAIP y generar malla de chips 224x224 px (224 m)
  2. Para cada chip, obtener footprint geografico (xmin,ymin,xmax,ymax)
  3. Intersectar con pixeles NLCD, ponderar por area de traslape
  4. Guardar chip + vector de proporciones

  NAIP : 224x224 px @ 1 m = 224 m  (input nativo DINOv2, 0 resize)
  DINOv2: 224 = 16x14  (16x16 = 256 patch tokens)
  NLCD : ~7.47 px @ 30 m -> ponderacion por area de interseccion

Salida: E:/Nuvopreprocesamiento_de_embonamiento/

Estrategia de memoria:
  - Guarda cada region a disco como .npy temporal
  - Al final, concatena con memmap para crear splits train/val
  - Nunca acumula >1 region en RAM
"""

import os
import sys
import json
import time
import shutil
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path

# --- Parametros -----------------------------------------------------------
CHIP_SIZE = 224         # NAIP pixels @ 1 m = 224 m (DINOv2 nativo)
NUM_CLASSES = 4
CLASS_NAMES = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']
MIN_VALID_RATIO = 0.5   # 50% pixeles validos minimo
SEED = 42
VAL_FRACTION = 0.15

OUTPUT_DIR = Path(r'E:\Nuvopreprocesamiento_de_embonamiento')
TEMP_DIR = OUTPUT_DIR / '_temp_regions'

# Fuentes
RAW_DIR = Path(r'c:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig'
               r'\hack_spectral_unmixing\data\raw')
NUEVAS_DIR = Path(r'E:\nuevaszonasusa')
EXTRAS_DIR = Path(r'E:\distintasregionesdeusa')

TEST_REGION = 'nola'

# Mapeo NLCD original -> 4 clases
NLCD_REMAP = {
    41: 0, 42: 0, 43: 0, 52: 0, 71: 0, 81: 0, 82: 0,  # Vegetacion
    31: 1,                                                 # Suelo
    11: 2, 90: 2, 95: 2,                                  # Agua
    21: 3, 22: 3, 23: 3, 24: 3,                           # Urbano
    12: -1,                                                # Ignorar
}


# --- Utilidades ------------------------------------------------------------

def necesita_remap(nlcd_data):
    return int(np.unique(nlcd_data).max()) > 10


def remapear_nlcd(nlcd_data):
    out = np.full_like(nlcd_data, -1, dtype=np.int8)
    for orig, nuevo in NLCD_REMAP.items():
        out[nlcd_data == orig] = nuevo
    return out


def calcular_proporciones_ponderadas(nlcd_src, nlcd_data, chip_bounds):
    """
    Proporciones NLCD ponderadas por area de interseccion con el chip NAIP.
    """
    xmin, ymin, xmax, ymax = chip_bounds
    nlcd_tf = nlcd_src.transform
    nlcd_res_x = abs(nlcd_tf.a)
    nlcd_res_y = abs(nlcd_tf.e)

    row_top, col_left = nlcd_src.index(xmin, ymax)
    row_bot, col_right = nlcd_src.index(xmax, ymin)

    r0 = max(0, min(row_top, row_bot))
    r1 = min(nlcd_data.shape[0], max(row_top, row_bot) + 1)
    c0 = max(0, min(col_left, col_right))
    c1 = min(nlcd_data.shape[1], max(col_left, col_right) + 1)

    if r0 >= r1 or c0 >= c1:
        return None

    area_por_clase = np.zeros(NUM_CLASSES, dtype=np.float64)
    area_total = 0.0

    for r in range(r0, r1):
        for c in range(c0, c1):
            clase = nlcd_data[r, c]
            if clase < 0:
                continue

            px_xmin = nlcd_tf.c + c * nlcd_tf.a
            px_xmax = px_xmin + nlcd_res_x
            px_ymax = nlcd_tf.f + r * nlcd_tf.e
            px_ymin = px_ymax - nlcd_res_y

            ix_min = max(xmin, px_xmin)
            ix_max = min(xmax, px_xmax)
            iy_min = max(ymin, px_ymin)
            iy_max = min(ymax, px_ymax)

            if ix_max <= ix_min or iy_max <= iy_min:
                continue

            area = (ix_max - ix_min) * (iy_max - iy_min)
            area_por_clase[clase] += area
            area_total += area

    if area_total == 0:
        return None

    return (area_por_clase / area_total).astype(np.float32)


def chip_es_valido(chip):
    """Valida chip sin overflow: usa any() por banda en vez de sum()."""
    # Revisar si al menos MIN_VALID_RATIO de pixeles tienen algun valor > 0
    # Evita chip.sum(axis=0) que causa overflow uint8->uint64
    any_nonzero = np.any(chip > 0, axis=0)  # (224, 224) bool
    valid_ratio = any_nonzero.mean()
    return valid_ratio >= MIN_VALID_RATIO


def extraer_chips_de_tile(naip_tile, nlcd_src, nlcd_data):
    """
    Genera malla de chips 224x224 sobre un tile NAIP.
    Retorna listas de chips y proporciones.
    """
    naip_tf = naip_tile.transform
    h, w = naip_tile.height, naip_tile.width

    n_rows = h // CHIP_SIZE
    n_cols = w // CHIP_SIZE

    chips = []
    proportions = []
    skip_invalid = 0
    skip_props = 0
    skip_nodata = 0

    for ri in range(n_rows):
        for ci in range(n_cols):
            row_start = ri * CHIP_SIZE
            col_start = ci * CHIP_SIZE

            window = Window(col_start, row_start, CHIP_SIZE, CHIP_SIZE)
            chip = naip_tile.read(window=window)

            if chip.shape[0] > 4:
                chip = chip[:4]
            elif chip.shape[0] < 4:
                skip_invalid += 1
                continue

            if not chip_es_valido(chip):
                skip_nodata += 1
                continue

            # Footprint geografico del chip
            x_ul, y_ul = naip_tf * (col_start, row_start)
            x_lr, y_lr = naip_tf * (col_start + CHIP_SIZE, row_start + CHIP_SIZE)

            xmin = min(x_ul, x_lr)
            xmax = max(x_ul, x_lr)
            ymin = min(y_ul, y_lr)
            ymax = max(y_ul, y_lr)

            props = calcular_proporciones_ponderadas(
                nlcd_src, nlcd_data, (xmin, ymin, xmax, ymax))
            if props is None:
                skip_props += 1
                continue

            chips.append(chip.astype(np.uint8))
            proportions.append(props)

    return chips, proportions, skip_invalid, skip_nodata, skip_props


def procesar_region_a_disco(nlcd_path, naip_paths, region_name, save_dir):
    """
    Procesa una region y guarda directamente a disco.
    Retorna numero de chips extraidos.
    """
    print(f"\n  Procesando region: {region_name}")
    print(f"    NLCD: {nlcd_path}")
    print(f"    NAIP tiles: {len(naip_paths)}")

    nlcd_src = rasterio.open(nlcd_path)
    nlcd_data = nlcd_src.read(1)

    if necesita_remap(nlcd_data):
        print(f"    -> Remapeando clases NLCD originales a 4 clases")
        nlcd_data = remapear_nlcd(nlcd_data)
    else:
        nlcd_data = nlcd_data.astype(np.int8)

    all_chips = []
    all_props = []
    total_skip_inv = 0
    total_skip_nd = 0
    total_skip_pr = 0

    for naip_path in naip_paths:
        try:
            naip_tile = rasterio.open(naip_path)
        except Exception as e:
            print(f"    WARN: no se pudo abrir {naip_path}: {e}")
            continue

        chips, props, sk_inv, sk_nd, sk_pr = extraer_chips_de_tile(
            naip_tile, nlcd_src, nlcd_data)

        all_chips.extend(chips)
        all_props.extend(props)
        total_skip_inv += sk_inv
        total_skip_nd += sk_nd
        total_skip_pr += sk_pr

        naip_tile.close()

    nlcd_src.close()

    n = len(all_chips)
    print(f"    -> Extraidos: {n} chips")
    print(f"    -> Saltados: {total_skip_pr} sin props, "
          f"{total_skip_nd} sin datos, {total_skip_inv} bandas invalidas")

    if n > 0:
        # Guardar a disco y liberar RAM
        save_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_dir / f'{region_name}_patches.npy',
                np.array(all_chips, dtype=np.uint8))
        np.save(save_dir / f'{region_name}_props.npy',
                np.array(all_props, dtype=np.float32))
        print(f"    -> Guardado en disco ({n} chips)")

    del all_chips, all_props
    return n


# --- Descubrir regiones por fuente -----------------------------------------

def descubrir_fuente1():
    naip_dir = RAW_DIR / 'naip'
    nlcd_dir = RAW_DIR / 'nlcd'
    regiones = []

    if not naip_dir.exists() or not nlcd_dir.exists():
        print("WARN: data/raw/naip o data/raw/nlcd no encontrados")
        return regiones

    naip_files = sorted(naip_dir.glob('NAIP_scene_*.tif'))
    for naip_f in naip_files:
        num = naip_f.stem.split('_')[-1]
        nlcd_f = nlcd_dir / f'NLCD_2021_scene_{num}.tif'
        if nlcd_f.exists():
            regiones.append({
                'name': f'raw_scene_{num}',
                'nlcd': str(nlcd_f),
                'naip': [str(naip_f)],
                'source': 'raw',
            })
    print(f"Fuente 1 (data/raw/): {len(regiones)} escenas")
    return regiones


def descubrir_fuente2():
    regiones = []
    if not NUEVAS_DIR.exists():
        print(f"WARN: {NUEVAS_DIR} no existe")
        return regiones

    region_names = ['seattle', 'nola', 'saltlake', 'miami', 'phoenix', 'charleston']
    for rname in region_names:
        nlcd_path = NUEVAS_DIR / f'nlcd_{rname}.tif'
        if not nlcd_path.exists():
            candidates = list(NUEVAS_DIR.glob(f'nlcd*{rname}*.tif'))
            if candidates:
                nlcd_path = candidates[0]
            else:
                print(f"  WARN: No se encontro NLCD para {rname}")
                continue

        naip_paths = sorted(NUEVAS_DIR.glob(f'naip_{rname}*.tif'))
        if not naip_paths:
            print(f"  WARN: No se encontraron tiles NAIP para {rname}")
            continue

        regiones.append({
            'name': rname,
            'nlcd': str(nlcd_path),
            'naip': [str(p) for p in naip_paths],
            'source': 'nuevas',
        })
    print(f"Fuente 2 (nuevaszonasusa): {len(regiones)} regiones")
    return regiones


def descubrir_fuente3():
    regiones = []
    if not EXTRAS_DIR.exists():
        print(f"WARN: {EXTRAS_DIR} no existe")
        return regiones

    for subdir in sorted(EXTRAS_DIR.iterdir()):
        if not subdir.is_dir():
            continue
        rname = subdir.name
        nlcd_candidates = sorted(subdir.glob('nlcd*.tif'))
        naip_candidates = sorted(subdir.glob('naip*.tif'))
        if not nlcd_candidates or not naip_candidates:
            print(f"  WARN: {rname} sin par NLCD/NAIP completo")
            continue
        regiones.append({
            'name': f'extra_{rname}',
            'nlcd': str(nlcd_candidates[0]),
            'naip': [str(p) for p in naip_candidates],
            'source': 'extras',
        })

    nlcd_sub3 = EXTRAS_DIR / 'nlcd_3classes.tif'
    naip_sub3 = EXTRAS_DIR / 'naip_subregion3.tif'
    if nlcd_sub3.exists() and naip_sub3.exists():
        regiones.append({
            'name': 'extra_subregion3',
            'nlcd': str(nlcd_sub3),
            'naip': [str(naip_sub3)],
            'source': 'extras',
        })

    print(f"Fuente 3 (distintasregionesdeusa): {len(regiones)} regiones")
    return regiones


# --- Merge: unir archivos temporales en splits finales ---------------------

def merge_region_files(region_names, temp_dir, out_patches_path, out_props_path,
                       shuffle_indices=None):
    """
    Concatena archivos de multiples regiones en un solo .npy.
    Carga una region a la vez para no agotar RAM.
    Si shuffle_indices se da, reordena.
    """
    # Primero contar total
    counts = []
    for rname in region_names:
        p_path = temp_dir / f'{rname}_props.npy'
        if p_path.exists():
            p = np.load(p_path, mmap_mode='r')
            counts.append((rname, len(p)))
        else:
            counts.append((rname, 0))

    total = sum(c for _, c in counts)
    if total == 0:
        return 0

    print(f"  Merging {total} chips de {len(counts)} regiones...")

    # Crear arrays de salida en disco (memmap)
    all_patches = np.lib.format.open_memmap(
        str(out_patches_path), mode='w+',
        dtype=np.uint8, shape=(total, 4, CHIP_SIZE, CHIP_SIZE))
    all_props = np.lib.format.open_memmap(
        str(out_props_path), mode='w+',
        dtype=np.float32, shape=(total, NUM_CLASSES))

    # Copiar region por region
    offset = 0
    for rname, count in counts:
        if count == 0:
            continue
        patches = np.load(temp_dir / f'{rname}_patches.npy', mmap_mode='r')
        props = np.load(temp_dir / f'{rname}_props.npy', mmap_mode='r')
        all_patches[offset:offset + count] = patches[:]
        all_props[offset:offset + count] = props[:]
        offset += count
        print(f"    {rname}: {count} chips (offset {offset})")

    # Shuffle in-place si se pide
    if shuffle_indices is not None:
        print("  Shuffling...")
        # Shuffle por bloques para no crear copia completa
        BLOCK = 10000
        temp_p = np.empty((BLOCK, 4, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8)
        temp_pr = np.empty((BLOCK, NUM_CLASSES), dtype=np.float32)

        # Fisher-Yates shuffle en bloques (aproximado: shuffle indices y reindex)
        # Mas simple: crear nuevo memmap con orden shuffled
        shuffled_patches_path = str(out_patches_path) + '.shuf.npy'
        shuffled_props_path = str(out_props_path) + '.shuf.npy'

        shuf_patches = np.lib.format.open_memmap(
            shuffled_patches_path, mode='w+',
            dtype=np.uint8, shape=(total, 4, CHIP_SIZE, CHIP_SIZE))
        shuf_props = np.lib.format.open_memmap(
            shuffled_props_path, mode='w+',
            dtype=np.float32, shape=(total, NUM_CLASSES))

        for start in range(0, total, BLOCK):
            end = min(start + BLOCK, total)
            idx_block = shuffle_indices[start:end]
            shuf_patches[start:end] = all_patches[idx_block]
            shuf_props[start:end] = all_props[idx_block]

        del all_patches, all_props, shuf_patches, shuf_props

        # Reemplazar archivos
        os.replace(shuffled_patches_path, str(out_patches_path))
        os.replace(shuffled_props_path, str(out_props_path))

    return total


# --- Main ------------------------------------------------------------------

def main():
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Descubrir regiones
    print("=" * 60)
    print("DESCUBRIENDO REGIONES")
    print("=" * 60)
    all_regions = descubrir_fuente1() + descubrir_fuente2() + descubrir_fuente3()
    print(f"\nTotal regiones: {len(all_regions)}")
    for r in all_regions:
        print(f"  {r['name']} ({r['source']}) - {len(r['naip'])} tiles NAIP")

    test_regions = [r for r in all_regions if r['name'] == TEST_REGION]
    train_regions = [r for r in all_regions if r['name'] != TEST_REGION]

    if not test_regions:
        print(f"\nERROR: Region de test '{TEST_REGION}' no encontrada!")
        sys.exit(1)

    # == PASO 1: Procesar cada region y guardar a disco ==
    print("\n" + "=" * 60)
    print("PASO 1: EXTRACCION POR REGION (guardado a disco)")
    print("=" * 60)
    region_counts = {}

    for reg in train_regions:
        n = procesar_region_a_disco(
            reg['nlcd'], reg['naip'], reg['name'], TEMP_DIR)
        region_counts[reg['name']] = n

    # Test region
    print("\n" + "=" * 60)
    print("PASO 1b: EXTRACCION TEST (New Orleans)")
    print("=" * 60)
    n_test = procesar_region_a_disco(
        test_regions[0]['nlcd'], test_regions[0]['naip'], TEST_REGION, TEMP_DIR)

    # == PASO 2: Crear splits train/val desde archivos temporales ==
    print("\n" + "=" * 60)
    print("PASO 2: MERGE Y SPLIT train/val")
    print("=" * 60)

    train_region_names = [r['name'] for r in train_regions if region_counts.get(r['name'], 0) > 0]
    n_total = sum(region_counts.get(r['name'], 0) for r in train_regions)

    if n_total == 0:
        print("ERROR: No se extrajeron chips!")
        sys.exit(1)

    # Shuffle indices
    np.random.seed(SEED)
    shuffle_idx = np.random.permutation(n_total)
    n_val = int(n_total * VAL_FRACTION)
    n_train = n_total - n_val

    print(f"  Total: {n_total} chips")
    print(f"  Train: {n_train}, Val: {n_val}")

    # Primero: merge todo en un archivo temporal shuffled
    all_patches_path = TEMP_DIR / '_all_patches.npy'
    all_props_path = TEMP_DIR / '_all_props.npy'

    merge_region_files(
        train_region_names, TEMP_DIR,
        all_patches_path, all_props_path,
        shuffle_indices=shuffle_idx)

    # Ahora split: leer con memmap y copiar segmentos
    print("\n  Creando split train...")
    all_p = np.load(all_patches_path, mmap_mode='r')
    all_pr = np.load(all_props_path, mmap_mode='r')

    np.save(OUTPUT_DIR / 'train_patches.npy', all_p[:n_train])
    np.save(OUTPUT_DIR / 'train_proportions.npy', all_pr[:n_train])

    print(f"  Creando split val...")
    np.save(OUTPUT_DIR / 'val_patches.npy', all_p[n_train:])
    np.save(OUTPUT_DIR / 'val_proportions.npy', all_pr[n_train:])

    del all_p, all_pr

    # Test: copiar directamente
    if n_test > 0:
        print("\n  Copiando test...")
        shutil.copy2(TEMP_DIR / f'{TEST_REGION}_patches.npy',
                      OUTPUT_DIR / 'test_patches.npy')
        shutil.copy2(TEMP_DIR / f'{TEST_REGION}_props.npy',
                      OUTPUT_DIR / 'test_proportions.npy')

    # == Estadisticas ==
    print("\n" + "=" * 60)
    print("ESTADISTICAS DE PROPORCIONES")
    print("=" * 60)
    for split_name in ['train', 'val', 'test']:
        p_path = OUTPUT_DIR / f'{split_name}_proportions.npy'
        if p_path.exists():
            p = np.load(p_path)
            print(f"\n  {split_name} ({len(p)} muestras):")
            for i, cn in enumerate(CLASS_NAMES):
                print(f"    {cn}: mean={p[:, i].mean():.4f}  "
                      f"std={p[:, i].std():.4f}  "
                      f"min={p[:, i].min():.4f}  "
                      f"max={p[:, i].max():.4f}")

    # Limpiar temp
    print("\n  Limpiando archivos temporales...")
    shutil.rmtree(TEMP_DIR, ignore_errors=True)

    # == Metadata ==
    elapsed = time.time() - t0
    metadata = {
        'chip_size_naip': CHIP_SIZE,
        'spatial_resolution_m': 224,
        'method': 'NAIP-first grid, area-weighted NLCD proportions',
        'nlcd_pixel_size_m': 30,
        'dinov2_input': '224x224 nativo (0 resize)',
        'num_classes': NUM_CLASSES,
        'num_channels': 4,
        'class_names': CLASS_NAMES,
        'dtype_patches': 'uint8',
        'dtype_proportions': 'float32',
        'splits': {
            'train': n_train,
            'val': n_val,
            'test': n_test,
        },
        'test_region': TEST_REGION,
        'train_regions': region_counts,
        'sources': {
            'raw': str(RAW_DIR),
            'nuevas': str(NUEVAS_DIR),
            'extras': str(EXTRAS_DIR),
        },
        'min_valid_ratio': MIN_VALID_RATIO,
        'seed': SEED,
        'val_fraction': VAL_FRACTION,
        'processing_time_s': round(elapsed, 1),
    }

    with open(OUTPUT_DIR / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"COMPLETADO en {elapsed / 60:.1f} minutos")
    print(f"Archivos guardados en: {OUTPUT_DIR}")
    print(f"  train: {n_train} chips  (4, 224, 224) uint8")
    print(f"  val:   {n_val} chips")
    print(f"  test:  {n_test} chips")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
