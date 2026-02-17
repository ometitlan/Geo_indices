"""
Procesar Nuevas Regiones para Entrenamiento
============================================

Extrae parches 32x32 de NAIP + proporciones de NLCD para 6 nuevas regiones.
Combina con datos existentes (usa_diverse) y genera splits train/val/test.

Region de TEST independiente: New Orleans (46.7% agua)
Regiones de TRAIN/VAL: Seattle, Salt Lake, Miami, Phoenix, Charleston

Uso:
    python scripts/procesar_nuevas_regiones.py
"""

import os
import sys
import glob
import json
import numpy as np
from pathlib import Path

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:
    print("ERROR: pip install rasterio")
    sys.exit(1)


# ============================================================================
# Configuracion
# ============================================================================

BASE_DIR = Path(__file__).parent.parent
NEW_DATA_DIR = r'E:\nuevaszonasusa'
EXISTING_DATA = BASE_DIR / 'data' / 'processed' / 'usa_diverse' / 'patches'
OUTPUT_DIR = Path(r'E:\Nuevos datos procesados')

# Regiones para train/val
TRAIN_REGIONS = ['seattle', 'saltlake', 'miami', 'phoenix', 'charleston']

# Region para test independiente
TEST_REGION = 'nola'  # New Orleans: 46.7% agua

# Parametros de extraccion
PATCH_SIZE = 32         # Pixeles NAIP (32m a 1m)
BLOCK_SIZE = 16         # Pixeles NLCD por bloque (16x16 = 480m)
MIN_VALID_RATIO = 0.5   # Minimo 50% de pixeles NAIP validos en el parche
SEED = 42

# Clases
CLASS_NAMES = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']


# ============================================================================
# Funciones auxiliares
# ============================================================================

def abrir_naip_tiles(region_name, data_dir):
    """Abre todos los tiles NAIP de una region y devuelve lista de datasets."""
    pattern = os.path.join(data_dir, f'naip_{region_name}*.tif')
    tile_paths = sorted(glob.glob(pattern))
    tiles = []
    for tp in tile_paths:
        src = rasterio.open(tp)
        tiles.append(src)
    return tiles


def encontrar_tile(tiles, x_geo, y_geo):
    """Encuentra el tile que contiene las coordenadas geograficas."""
    for tile in tiles:
        bounds = tile.bounds
        if (bounds.left <= x_geo <= bounds.right and
            bounds.bottom <= y_geo <= bounds.top):
            return tile
    return None


def leer_parche_naip(tile, x_geo, y_geo, patch_size_m=32):
    """Lee un parche de 32x32 centrado en coordenadas geograficas."""
    try:
        row, col = tile.index(x_geo, y_geo)
        half = patch_size_m // 2

        # Verificar limites
        row_start = row - half
        col_start = col - half
        if (row_start < 0 or col_start < 0 or
            row_start + patch_size_m > tile.height or
            col_start + patch_size_m > tile.width):
            return None

        window = Window(col_start, row_start, patch_size_m, patch_size_m)
        patch = tile.read(window=window)  # (4, 32, 32) uint8

        # Verificar que no sea todo ceros (nodata)
        if patch.max() == 0:
            return None

        # Verificar minimo de pixeles validos
        valid_ratio = (patch.sum(axis=0) > 0).mean()
        if valid_ratio < MIN_VALID_RATIO:
            return None

        return patch.astype(np.float32)

    except Exception:
        return None


def extraer_parches_region(region_name, data_dir, max_patches=None):
    """
    Extrae parches y proporciones de una region.

    Divide NLCD en bloques de BLOCK_SIZE x BLOCK_SIZE.
    Para cada bloque, calcula proporciones y extrae un parche NAIP.

    Returns:
        patches: (N, 4, 32, 32) float32
        proportions: (N, 4) float32
    """
    print(f"\n  --- Procesando {region_name.upper()} ---")

    # Abrir NLCD
    nlcd_path = os.path.join(data_dir, f'nlcd_{region_name}.tif')
    with rasterio.open(nlcd_path) as nlcd_src:
        nlcd = nlcd_src.read(1)  # (H, W) uint8
        nlcd_transform = nlcd_src.transform
        nlcd_crs = nlcd_src.crs
        nlcd_h, nlcd_w = nlcd.shape
        print(f"    NLCD: {nlcd_w}x{nlcd_h}")

    # Abrir tiles NAIP
    naip_tiles = abrir_naip_tiles(region_name, data_dir)
    print(f"    NAIP: {len(naip_tiles)} tiles")

    # Numero de bloques
    n_block_rows = nlcd_h // BLOCK_SIZE
    n_block_cols = nlcd_w // BLOCK_SIZE
    total_blocks = n_block_rows * n_block_cols
    print(f"    Bloques: {n_block_rows}x{n_block_cols} = {total_blocks}")

    patches = []
    proportions = []
    skipped = 0

    np.random.seed(SEED)

    for bi in range(n_block_rows):
        for bj in range(n_block_cols):
            if max_patches and len(patches) >= max_patches:
                break

            # Rango NLCD del bloque
            r0 = bi * BLOCK_SIZE
            c0 = bj * BLOCK_SIZE
            r1 = r0 + BLOCK_SIZE
            c1 = c0 + BLOCK_SIZE

            block = nlcd[r0:r1, c0:c1]

            # Calcular proporciones
            total_px = block.size
            props = np.zeros(4, dtype=np.float32)
            for c in range(4):
                props[c] = (block == c).sum() / total_px

            # Saltar si proporciones no suman ~1
            if props.sum() < 0.5:
                skipped += 1
                continue

            props = props / props.sum()

            # Centro geografico del bloque
            center_r = r0 + BLOCK_SIZE // 2
            center_c = c0 + BLOCK_SIZE // 2
            x_geo = nlcd_transform.c + center_c * nlcd_transform.a + center_r * nlcd_transform.b
            y_geo = nlcd_transform.f + center_c * nlcd_transform.d + center_r * nlcd_transform.e

            # Buscar tile NAIP y extraer parche
            tile = encontrar_tile(naip_tiles, x_geo, y_geo)
            if tile is None:
                skipped += 1
                continue

            # Posicion aleatoria dentro del bloque (en coords geo)
            offset_x = np.random.uniform(-200, 200)
            offset_y = np.random.uniform(-200, 200)

            patch = leer_parche_naip(tile, x_geo + offset_x, y_geo + offset_y)
            if patch is None:
                # Intentar en el centro exacto
                patch = leer_parche_naip(tile, x_geo, y_geo)
            if patch is None:
                skipped += 1
                continue

            patches.append(patch)
            proportions.append(props)

        if max_patches and len(patches) >= max_patches:
            break

        if (bi + 1) % 20 == 0:
            print(f"      Fila {bi+1}/{n_block_rows}: "
                  f"{len(patches)} parches, {skipped} descartados")

    # Cerrar tiles
    for t in naip_tiles:
        t.close()

    patches = np.array(patches) if patches else np.zeros((0, 4, PATCH_SIZE, PATCH_SIZE))
    proportions = np.array(proportions) if proportions else np.zeros((0, 4))

    print(f"    Resultado: {len(patches)} parches, {skipped} descartados")

    # Estadisticas de proporciones
    if len(proportions) > 0:
        for i, name in enumerate(CLASS_NAMES):
            mean_p = proportions[:, i].mean()
            print(f"      {name:<14}: {mean_p:.3f} ({mean_p*100:.1f}%)")

    return patches, proportions


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 70)
    print("  PROCESAR NUEVAS REGIONES - HACK SPECTRAL UNMIXING")
    print("=" * 70)
    print(f"  Salida: {OUTPUT_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -------------------------------------------------
    # 1. Extraer parches de regiones de TRAIN/VAL
    # -------------------------------------------------
    print("\n[1/4] EXTRAYENDO PARCHES DE NUEVAS REGIONES (TRAIN/VAL)")
    print("=" * 70)

    all_new_patches = []
    all_new_proportions = []

    for region in TRAIN_REGIONS:
        patches, proportions = extraer_parches_region(region, NEW_DATA_DIR)
        all_new_patches.append(patches)
        all_new_proportions.append(proportions)
        print(f"    Acumulado: {sum(p.shape[0] for p in all_new_patches)} parches")

    new_patches = np.concatenate(all_new_patches, axis=0)
    new_proportions = np.concatenate(all_new_proportions, axis=0)

    print(f"\n  Total parches nuevos (train/val): {len(new_patches)}")

    # -------------------------------------------------
    # 2. Extraer parches de region TEST (New Orleans)
    # -------------------------------------------------
    print("\n[2/4] EXTRAYENDO PARCHES DE REGION TEST (NEW ORLEANS)")
    print("=" * 70)

    test_patches, test_proportions = extraer_parches_region(
        TEST_REGION, NEW_DATA_DIR
    )

    print(f"\n  Total parches test (NOLA): {len(test_patches)}")

    # -------------------------------------------------
    # 3. Combinar con datos existentes
    # -------------------------------------------------
    print("\n[3/4] COMBINANDO CON DATOS EXISTENTES")
    print("=" * 70)

    # Cargar datos existentes (train + val, el test existente se descarta)
    existing_train = np.load(EXISTING_DATA / 'train_patches.npy')
    existing_train_props = np.load(EXISTING_DATA / 'train_proportions.npy')
    existing_val = np.load(EXISTING_DATA / 'val_patches.npy')
    existing_val_props = np.load(EXISTING_DATA / 'val_proportions.npy')

    print(f"  Existente train: {existing_train.shape[0]} parches")
    print(f"  Existente val:   {existing_val.shape[0]} parches")
    print(f"  Nuevos:          {new_patches.shape[0]} parches")

    # Combinar existente train + val + nuevos
    combined_patches = np.concatenate([
        existing_train, existing_val, new_patches
    ], axis=0)
    combined_proportions = np.concatenate([
        existing_train_props, existing_val_props, new_proportions
    ], axis=0)

    print(f"  Combinado total: {combined_patches.shape[0]} parches")

    # Shuffle
    np.random.seed(SEED)
    indices = np.random.permutation(len(combined_patches))
    combined_patches = combined_patches[indices]
    combined_proportions = combined_proportions[indices]

    # Split 85% train / 15% val
    n_total = len(combined_patches)
    n_val = int(n_total * 0.15)
    n_train = n_total - n_val

    train_patches = combined_patches[:n_train]
    train_proportions = combined_proportions[:n_train]
    val_patches = combined_patches[n_train:]
    val_proportions = combined_proportions[n_train:]

    print(f"\n  Split final:")
    print(f"    Train: {n_train} parches")
    print(f"    Val:   {n_val} parches")
    print(f"    Test:  {len(test_patches)} parches (New Orleans - independiente)")

    # -------------------------------------------------
    # 4. Guardar
    # -------------------------------------------------
    print("\n[4/4] GUARDANDO DATASET")
    print("=" * 70)

    np.save(OUTPUT_DIR / 'train_patches.npy', train_patches)
    np.save(OUTPUT_DIR / 'train_proportions.npy', train_proportions)
    np.save(OUTPUT_DIR / 'val_patches.npy', val_patches)
    np.save(OUTPUT_DIR / 'val_proportions.npy', val_proportions)
    np.save(OUTPUT_DIR / 'test_patches.npy', test_patches)
    np.save(OUTPUT_DIR / 'test_proportions.npy', test_proportions)

    # Metadata
    metadata = {
        'num_samples': n_total + len(test_patches),
        'patch_size': PATCH_SIZE,
        'num_classes': 4,
        'num_channels': 4,
        'class_names': CLASS_NAMES,
        'splits': {
            'train': n_train,
            'val': n_val,
            'test': len(test_patches),
        },
        'source': 'NAIP + NLCD 2021',
        'train_regions': {
            'existing': ['california', 'texas', 'florida', 'colorado', 'new_york'],
            'new': TRAIN_REGIONS,
        },
        'test_region': TEST_REGION,
        'block_size_nlcd': BLOCK_SIZE,
        'train_class_means': {
            name: float(train_proportions[:, i].mean())
            for i, name in enumerate(CLASS_NAMES)
        },
        'test_class_means': {
            name: float(test_proportions[:, i].mean())
            for i, name in enumerate(CLASS_NAMES)
        },
    }

    meta_path = OUTPUT_DIR / 'metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata: {meta_path}")

    # Tamanos de archivos
    for name in ['train_patches', 'train_proportions', 'val_patches',
                  'val_proportions', 'test_patches', 'test_proportions']:
        fp = OUTPUT_DIR / f'{name}.npy'
        size_mb = fp.stat().st_size / (1024 * 1024)
        print(f"  {name}.npy: {size_mb:.1f} MB")

    # -------------------------------------------------
    # Resumen final
    # -------------------------------------------------
    print("\n" + "=" * 70)
    print("  PROCESAMIENTO COMPLETADO")
    print("=" * 70)

    print(f"\n  Directorio: {OUTPUT_DIR}")

    print(f"\n  TRAIN ({n_train} parches):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<14}: {train_proportions[:, i].mean():.3f} ({train_proportions[:, i].mean()*100:.1f}%)")

    print(f"\n  VAL ({n_val} parches):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<14}: {val_proportions[:, i].mean():.3f} ({val_proportions[:, i].mean()*100:.1f}%)")

    print(f"\n  TEST - New Orleans ({len(test_patches)} parches):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<14}: {test_proportions[:, i].mean():.3f} ({test_proportions[:, i].mean()*100:.1f}%)")

    print("\n  Regiones de entrenamiento (10 total):")
    print("    Existentes: California, Austin TX, Orlando FL, Denver CO, Hudson Valley NY")
    print("    Nuevas:     Seattle WA, Salt Lake UT, Miami FL, Phoenix AZ, Charleston SC")
    print(f"  Region de test: New Orleans / Delta Mississippi, LA")
    print("=" * 70)


if __name__ == '__main__':
    main()
