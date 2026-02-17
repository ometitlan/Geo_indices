# -*- coding: utf-8 -*-
"""
generar_csv_database.py
=======================
Genera un CSV con la base de datos completa de chips procesados.
Lee los .npy del directorio de datos procesados y genera
un CSV con metadatos de cada chip.

Columnas:
  chip_id, split, prop_vegetacion, prop_suelo, prop_agua, prop_urbano,
  clase_dominante, prop_dominante, n_clases_presentes,
  mean_R, mean_G, mean_B, mean_NIR
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import time

DATA_DIR = Path(r'E:\Nuvopreprocesamiento_de_embonamiento')
CLASS_NAMES = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']


def procesar_split(split_name, patches_file, props_file):
    """Genera filas del DataFrame para un split."""
    print(f"  Procesando {split_name}...")

    props = np.load(props_file)
    # Cargar patches con memmap para calcular medias sin agotar RAM
    patches = np.load(patches_file, mmap_mode='r')

    n = len(props)
    print(f"    {n} chips")

    rows = []
    BLOCK = 5000
    for start in range(0, n, BLOCK):
        end = min(start + BLOCK, n)

        # Leer bloque de patches
        block_patches = np.array(patches[start:end], dtype=np.float32)
        block_props = props[start:end]

        for i in range(end - start):
            global_idx = start + i
            p = block_props[i]
            chip = block_patches[i]  # (4, 224, 224)

            # Clase dominante
            clase_dom = int(np.argmax(p))
            prop_dom = float(p[clase_dom])

            # Clases presentes (proporcion > 1%)
            n_clases = int((p > 0.01).sum())

            # Medias espectrales por banda
            mean_r = float(chip[0].mean())
            mean_g = float(chip[1].mean())
            mean_b = float(chip[2].mean())
            mean_nir = float(chip[3].mean())

            rows.append({
                'chip_id': f'{split_name}_{global_idx:06d}',
                'split': split_name,
                'prop_vegetacion': round(float(p[0]), 6),
                'prop_suelo': round(float(p[1]), 6),
                'prop_agua': round(float(p[2]), 6),
                'prop_urbano': round(float(p[3]), 6),
                'clase_dominante': CLASS_NAMES[clase_dom],
                'prop_dominante': round(prop_dom, 4),
                'n_clases_presentes': n_clases,
                'mean_R': round(mean_r, 2),
                'mean_G': round(mean_g, 2),
                'mean_B': round(mean_b, 2),
                'mean_NIR': round(mean_nir, 2),
            })

        if (end % 50000) < BLOCK:
            print(f"    ... {end}/{n} chips procesados")

    return rows


def main():
    t0 = time.time()

    # Verificar archivos
    splits = {}
    for sname in ['train', 'val', 'test']:
        p_file = DATA_DIR / f'{sname}_patches.npy'
        pr_file = DATA_DIR / f'{sname}_proportions.npy'
        if p_file.exists() and pr_file.exists():
            splits[sname] = (p_file, pr_file)
        else:
            print(f"  WARN: {sname} no encontrado, saltando")

    if not splits:
        print("ERROR: No se encontraron datos!")
        return

    # Procesar cada split
    all_rows = []
    for sname, (p_file, pr_file) in splits.items():
        rows = procesar_split(sname, p_file, pr_file)
        all_rows.extend(rows)

    # Crear DataFrame
    print(f"\n  Creando DataFrame con {len(all_rows)} filas...")
    df = pd.DataFrame(all_rows)

    # Guardar CSV
    csv_path = DATA_DIR / 'database.csv'
    df.to_csv(csv_path, index=False)
    print(f"  CSV guardado: {csv_path}")
    print(f"  Tamano: {csv_path.stat().st_size / 1e6:.1f} MB")

    # Resumen
    print(f"\n{'=' * 60}")
    print("RESUMEN DE LA BASE DE DATOS")
    print(f"{'=' * 60}")
    print(f"\nTotal chips: {len(df)}")
    print(f"\nPor split:")
    print(df.groupby('split').size().to_string())
    print(f"\nClase dominante (todos):")
    print(df['clase_dominante'].value_counts().to_string())
    print(f"\nClase dominante por split:")
    print(df.groupby(['split', 'clase_dominante']).size().unstack(fill_value=0).to_string())
    print(f"\nProporciones medias por split:")
    for sname in ['train', 'val', 'test']:
        sub = df[df['split'] == sname]
        if len(sub) > 0:
            print(f"\n  {sname}:")
            for cn in CLASS_NAMES:
                col = f'prop_{cn.lower()}'
                print(f"    {cn}: {sub[col].mean():.4f} +/- {sub[col].std():.4f}")

    print(f"\nMedias espectrales por split:")
    for sname in ['train', 'val', 'test']:
        sub = df[df['split'] == sname]
        if len(sub) > 0:
            print(f"  {sname}: R={sub['mean_R'].mean():.1f}  "
                  f"G={sub['mean_G'].mean():.1f}  "
                  f"B={sub['mean_B'].mean():.1f}  "
                  f"NIR={sub['mean_NIR'].mean():.1f}")

    print(f"\nN clases presentes (>1%):")
    print(df['n_clases_presentes'].value_counts().sort_index().to_string())

    elapsed = time.time() - t0
    print(f"\nCompletado en {elapsed / 60:.1f} minutos")


if __name__ == '__main__':
    main()
