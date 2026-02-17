# Integrar Regiones Extra a Dataset Existente
# Procesa 6 regiones adicionales y las integra con el dataset existente.
# Mantiene New Orleans como test independiente.
# Uso: python scripts/integrar_regiones_extra.py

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

EXTRA_DATA_DIR = r'E:\distintasregionesdeusa'
EXISTING_PROCESSED = Path(r'E:\Nuevos datos procesados')
OUTPUT_DIR = EXISTING_PROCESSED  # Sobreescribe con version ampliada

PATCH_SIZE = 32
BLOCK_SIZE = 16
MIN_VALID_RATIO = 0.5
SEED = 42
CLASS_NAMES = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']

# Definicion de regiones extra
EXTRA_REGIONS = {
    'losangeles': {
        'naip_pattern': 'losangeles/naip_ca_losangeles*.tif',
        'nlcd_path': 'losangeles/nlcd_ca_losangeles.tif',
    },
    'phoenix_ext': {
        'naip_pattern': 'phoenix/naip_az_phoenix*.tif',
        'nlcd_path': 'phoenix/nlcd_az_phoenix.tif',
    },
    'portland': {
        'naip_pattern': 'portland/naip_or_portland*.tif',
        'nlcd_path': 'portland/nlcd_or_portland.tif',
    },
    'riogrande': {
        'naip_pattern': 'riogrande/naip_nm_riogrande*.tif',
        'nlcd_path': 'riogrande/nlcd_nm_riogrande.tif',
    },
    'tahoe': {
        'naip_pattern': 'tahoe/naip_nv_tahoe*.tif',
        'nlcd_path': 'tahoe/nlcd_nv_tahoe.tif',
    },
    'subregion3': {
        'naip_pattern': 'naip_subregion3.tif',
        'nlcd_path': 'nlcd_3classes.tif',
    },
}


# ============================================================================
# Funciones (mismas que procesar_nuevas_regiones.py)
# ============================================================================

def encontrar_tile(tiles, x_geo, y_geo):
    for tile in tiles:
        b = tile.bounds
        if b.left <= x_geo <= b.right and b.bottom <= y_geo <= b.top:
            return tile
    return None


def leer_parche_naip(tile, x_geo, y_geo):
    try:
        row, col = tile.index(x_geo, y_geo)
        half = PATCH_SIZE // 2
        r0, c0 = row - half, col - half
        if r0 < 0 or c0 < 0 or r0 + PATCH_SIZE > tile.height or c0 + PATCH_SIZE > tile.width:
            return None
        window = Window(c0, r0, PATCH_SIZE, PATCH_SIZE)
        patch = tile.read(window=window)
        if patch.max() == 0:
            return None
        if (patch.sum(axis=0) > 0).mean() < MIN_VALID_RATIO:
            return None
        return patch.astype(np.float32)
    except Exception:
        return None


def extraer_parches_region(region_name, region_cfg, data_dir):
    print(f"\n  --- Procesando {region_name.upper()} ---")

    nlcd_path = os.path.join(data_dir, region_cfg['nlcd_path'])
    with rasterio.open(nlcd_path) as nlcd_src:
        nlcd = nlcd_src.read(1)
        nlcd_transform = nlcd_src.transform
        nlcd_h, nlcd_w = nlcd.shape
        print(f"    NLCD: {nlcd_w}x{nlcd_h}")

    tile_paths = sorted(glob.glob(os.path.join(data_dir, region_cfg['naip_pattern'])))
    naip_tiles = [rasterio.open(tp) for tp in tile_paths]
    print(f"    NAIP: {len(naip_tiles)} tiles")

    n_block_rows = nlcd_h // BLOCK_SIZE
    n_block_cols = nlcd_w // BLOCK_SIZE
    print(f"    Bloques: {n_block_rows}x{n_block_cols} = {n_block_rows * n_block_cols}")

    patches = []
    proportions = []
    skipped = 0

    np.random.seed(SEED + hash(region_name) % 10000)

    for bi in range(n_block_rows):
        for bj in range(n_block_cols):
            r0 = bi * BLOCK_SIZE
            c0 = bj * BLOCK_SIZE
            block = nlcd[r0:r0+BLOCK_SIZE, c0:c0+BLOCK_SIZE]

            props = np.zeros(4, dtype=np.float32)
            for c in range(4):
                props[c] = (block == c).sum() / block.size
            if props.sum() < 0.5:
                skipped += 1
                continue
            props = props / props.sum()

            center_r = r0 + BLOCK_SIZE // 2
            center_c = c0 + BLOCK_SIZE // 2
            x_geo = nlcd_transform.c + center_c * nlcd_transform.a + center_r * nlcd_transform.b
            y_geo = nlcd_transform.f + center_c * nlcd_transform.d + center_r * nlcd_transform.e

            tile = encontrar_tile(naip_tiles, x_geo, y_geo)
            if tile is None:
                skipped += 1
                continue

            offset_x = np.random.uniform(-200, 200)
            offset_y = np.random.uniform(-200, 200)
            patch = leer_parche_naip(tile, x_geo + offset_x, y_geo + offset_y)
            if patch is None:
                patch = leer_parche_naip(tile, x_geo, y_geo)
            if patch is None:
                skipped += 1
                continue

            patches.append(patch)
            proportions.append(props)

        if (bi + 1) % 20 == 0:
            print(f"      Fila {bi+1}/{n_block_rows}: "
                  f"{len(patches)} parches, {skipped} desc.")

    for t in naip_tiles:
        t.close()

    patches = np.array(patches) if patches else np.zeros((0, 4, PATCH_SIZE, PATCH_SIZE))
    proportions = np.array(proportions) if proportions else np.zeros((0, 4))

    print(f"    Resultado: {len(patches)} parches, {skipped} descartados")
    if len(proportions) > 0:
        for i, name in enumerate(CLASS_NAMES):
            print(f"      {name:<14}: {proportions[:, i].mean():.3f} ({proportions[:, i].mean()*100:.1f}%)")

    return patches, proportions


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 70)
    print("  INTEGRAR REGIONES EXTRA - HACK SPECTRAL UNMIXING")
    print("=" * 70)

    # -------------------------------------------------
    # 1. Extraer parches de regiones extra
    # -------------------------------------------------
    print("\n[1/3] EXTRAYENDO PARCHES DE REGIONES EXTRA")
    print("=" * 70)

    extra_patches_list = []
    extra_proportions_list = []

    for reg_name, reg_cfg in EXTRA_REGIONS.items():
        p, r = extraer_parches_region(reg_name, reg_cfg, EXTRA_DATA_DIR)
        extra_patches_list.append(p)
        extra_proportions_list.append(r)
        total = sum(x.shape[0] for x in extra_patches_list)
        print(f"    Acumulado: {total} parches")

    extra_patches = np.concatenate(extra_patches_list, axis=0)
    extra_proportions = np.concatenate(extra_proportions_list, axis=0)
    print(f"\n  Total parches extra: {len(extra_patches)}")

    # -------------------------------------------------
    # 2. Cargar datos existentes y combinar
    # -------------------------------------------------
    print("\n[2/3] COMBINANDO CON DATASET EXISTENTE")
    print("=" * 70)

    # Cargar train y val existentes
    existing_train_p = np.load(EXISTING_PROCESSED / 'train_patches.npy')
    existing_train_r = np.load(EXISTING_PROCESSED / 'train_proportions.npy')
    existing_val_p = np.load(EXISTING_PROCESSED / 'val_patches.npy')
    existing_val_r = np.load(EXISTING_PROCESSED / 'val_proportions.npy')

    # Test se mantiene igual (New Orleans)
    test_patches = np.load(EXISTING_PROCESSED / 'test_patches.npy')
    test_proportions = np.load(EXISTING_PROCESSED / 'test_proportions.npy')

    print(f"  Existente train:  {existing_train_p.shape[0]} parches")
    print(f"  Existente val:    {existing_val_p.shape[0]} parches")
    print(f"  Existente test:   {test_patches.shape[0]} parches (New Orleans - NO se toca)")
    print(f"  Nuevos extra:     {extra_patches.shape[0]} parches")

    # Combinar train + val existentes + nuevos extra
    combined_patches = np.concatenate([
        existing_train_p, existing_val_p, extra_patches
    ], axis=0)
    combined_proportions = np.concatenate([
        existing_train_r, existing_val_r, extra_proportions
    ], axis=0)

    print(f"  Combinado total:  {combined_patches.shape[0]} parches")

    # Liberar memoria
    del existing_train_p, existing_val_p, extra_patches
    del existing_train_r, existing_val_r, extra_proportions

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

    del combined_patches, combined_proportions

    print(f"\n  Split final:")
    print(f"    Train: {n_train} parches")
    print(f"    Val:   {n_val} parches")
    print(f"    Test:  {len(test_patches)} parches (New Orleans)")

    # -------------------------------------------------
    # 3. Guardar
    # -------------------------------------------------
    print("\n[3/3] GUARDANDO DATASET AMPLIADO")
    print("=" * 70)

    np.save(OUTPUT_DIR / 'train_patches.npy', train_patches)
    np.save(OUTPUT_DIR / 'train_proportions.npy', train_proportions)
    np.save(OUTPUT_DIR / 'val_patches.npy', val_patches)
    np.save(OUTPUT_DIR / 'val_proportions.npy', val_proportions)
    # Test ya existe, pero guardamos por consistencia
    np.save(OUTPUT_DIR / 'test_patches.npy', test_patches)
    np.save(OUTPUT_DIR / 'test_proportions.npy', test_proportions)

    # Metadata
    metadata = {
        'num_samples': n_train + n_val + len(test_patches),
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
            'original': ['california', 'texas', 'florida', 'colorado', 'new_york'],
            'batch_1': ['seattle', 'saltlake', 'miami', 'phoenix', 'charleston'],
            'batch_2': ['losangeles', 'phoenix_ext', 'portland', 'riogrande', 'tahoe', 'subregion3'],
        },
        'test_region': 'nola (New Orleans)',
        'total_regions_train': 16,
        'block_size_nlcd': BLOCK_SIZE,
        'train_class_means': {
            name: float(train_proportions[:, i].mean())
            for i, name in enumerate(CLASS_NAMES)
        },
        'val_class_means': {
            name: float(val_proportions[:, i].mean())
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

    for name in ['train_patches', 'train_proportions', 'val_patches',
                  'val_proportions', 'test_patches', 'test_proportions']:
        fp = OUTPUT_DIR / f'{name}.npy'
        size_mb = fp.stat().st_size / (1024 * 1024)
        print(f"  {name}.npy: {size_mb:.1f} MB")

    # -------------------------------------------------
    # Resumen
    # -------------------------------------------------
    print("\n" + "=" * 70)
    print("  INTEGRACION COMPLETADA")
    print("=" * 70)

    print(f"\n  TRAIN ({n_train} parches):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<14}: {train_proportions[:, i].mean()*100:.1f}%")

    print(f"\n  VAL ({n_val} parches):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<14}: {val_proportions[:, i].mean()*100:.1f}%")

    print(f"\n  TEST - New Orleans ({len(test_patches)} parches):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<14}: {test_proportions[:, i].mean()*100:.1f}%")

    print(f"\n  Total regiones de entrenamiento: 16")
    print(f"    Original:  California, Austin TX, Orlando FL, Denver CO, Hudson Valley NY")
    print(f"    Batch 1:   Seattle WA, Salt Lake UT, Miami FL, Phoenix AZ, Charleston SC")
    print(f"    Batch 2:   Los Angeles CA, Phoenix ext, Portland OR, Rio Grande NM, Tahoe NV, Subregion3")
    print(f"  Test: New Orleans / Delta Mississippi, LA")
    print("=" * 70)


if __name__ == '__main__':
    main()
