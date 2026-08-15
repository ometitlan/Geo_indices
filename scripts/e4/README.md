# Pipeline E4

E4 predice pobreza ACS por tracto a partir de bolsas de imágenes NAIP. Los
datos, imágenes, features y corridas permanecen bajo `data/` y `outputs/`.

## Flujo canónico

```text
ACS B17001 + TIGER tractos
  -> selección de tractos
  -> cuadrícula no solapada
  -> inventario STAC NAIP
  -> descarga reanudable de ventanas
  -> control visual
  -> embeddings DINOv3 congelados
  -> split por condado
  -> controles + bagged MLP
```

## Expansión actual

```powershell
C:/ProgramData/Anaconda3/envs/pytorch/python.exe scripts/e4/select_e4_expansion_tracts.py `
  --output-dir data/processed/e4/expansion_v1 `
  --target-tracts 200 --target-chips-per-tract 64 `
  --min-nominal-chip-capacity 64 --seed 42

C:/ProgramData/Anaconda3/envs/pytorch/python.exe scripts/e4/plan_e4_tract_chip_grid.py `
  --tracts data/processed/e4/expansion_v1/selected_tracts.csv `
  --tiger-dir data/raw/e4/census_2022/tiger/tract `
  --output-manifest data/processed/e4/expansion_v1/tract_chip_grid_plan_64.jsonl `
  --output-summary data/processed/e4/expansion_v1/tract_chip_grid_plan_64.csv `
  --output-audit data/processed/e4/expansion_v1/tract_chip_grid_plan_64_audit.json `
  --target-chips 64 --chip-size-m 224 --min-inside-ratio 0.90

C:/ProgramData/Anaconda3/envs/pytorch/python.exe scripts/e4/index_e4_naip_stac.py `
  --plan data/processed/e4/expansion_v1/tract_chip_grid_plan_64.jsonl `
  --cache-dir data/raw/e4/expansion_v1/stac_cache `
  --output-manifest data/processed/e4/expansion_v1/naip_stac_inventory.jsonl `
  --output-summary data/processed/e4/expansion_v1/naip_stac_inventory.csv `
  --output-audit data/processed/e4/expansion_v1/naip_stac_inventory_audit.json `
  --start-year 2017 --end-year 2022 --workers 6

C:/ProgramData/Anaconda3/envs/pytorch/python.exe scripts/e4/download_e4_naip_chips.py `
  --inventory data/processed/e4/expansion_v1/naip_stac_inventory.jsonl `
  --output-root data/raw/e4/expansion_v1/naip_chips `
  --output-manifest data/processed/e4/expansion_v1/naip_download_manifest.jsonl `
  --output-audit data/processed/e4/expansion_v1/naip_download_audit.json `
  --workers 2
```

Resultado planeado: 200 tractos, 200 condados y 12,552 JPEG.

## Después de descargar

1. ejecutar el control visual con `audit_e4_naip_visual_quality.py`;
2. construir un manifiesto combinado sin duplicados;
3. extraer embeddings con `extract_e4_naip_pooler.py`;
4. actualizar y reconstruir el split con `build_e4_county_split.py`;
5. generar controles con `aggregate_e4_naip_tract_features.py` y
   `run_e4_naip_tract_comparison.py`;
6. entrenar `train_e4_naip_bagged_mlp.py` en cinco semillas;
7. evaluar test sólo después de seleccionar la arquitectura con validación.

El manifiesto combinado de 694 + 200 tractos todavía debe implementarse. No se
debe reutilizar el split anterior después de integrar la expansión.

## Modelo vigente

```text
bolsa aleatoria de hasta 64 embeddings de 384 dimensiones
  -> media + desviación estándar
  -> vector de 768 dimensiones
  -> MLP 768 -> 32 -> 1
```

Cada tracto aporta cuatro bolsas por época. La loss es Huber sobre pobreza
estandarizada y el checkpoint se selecciona por MAE de validación.

Configuraciones conservadas:

- `configs/e4/e4_naip_county_split_seed42.json`;
- `configs/e4/e4_naip_tract_comparison_v1.json`;
- `configs/e4/e4_naip_bagged_mlp_v1.json`.

## Dependencias

```bash
pip install -r scripts/e4/requirements.txt
```

La explicación científica está en `docs/e4_geo_indices_method.md`.