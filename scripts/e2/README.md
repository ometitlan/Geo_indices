# Pipeline E2

E2 conserva códigos NLCD crudos, deriva localmente una taxonomía de seis clases
y predice proporciones de cobertura por chip con DINOv3.

```text
tree, low_vegetation, crop, barren, water, urban
```

## Expandir con el catálogo V3

```powershell
python scripts/e2/generate_gee_e2_expansion_screening.py
python scripts/e2/select_e2_expansion_candidates.py --csv <screening.csv>
python scripts/e2/generate_gee_e2_expansion_export.py `
  --config configs/e2/e2_expansion_regions_v3_selected.json `
  --output scripts/gee/e2_export_expansion_regions_v3.js
```

Organizar los GeoTIFF descargados y construir el manifest:

```powershell
python scripts/e0/organize_gee_e0_exports.py --source <descargas>
python scripts/e2/build_e2_multiclass_manifest.py --taxonomy e2_6class
python scripts/e2/audit_e2_manifest.py
python scripts/e2/create_e2_region_split.py
```

## Features y controles

```powershell
python scripts/e2/extract_e2_features.py --device cuda
python scripts/e2/create_e2_feature_analysis_notebook.py
python scripts/e2/train_e2_feature_head.py `
  --experiment-name <nombre_unico> --device cuda
```

## Tokens espaciales y validación geográfica

```powershell
python scripts/e2/extract_e2_token_features.py --device cuda
python scripts/e2/run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_groupkfold_v1 `
  --folds 5 --epochs 30 --batch-size 64 --device cuda
```

Los mapas de tokens son diagnósticos contextuales, no ground truth pixel-level.

## Modelos conservados

- `train_e2_token_head.py`: baseline token-level;
- `train_e2_split_attention_head.py`: cabeza eficiente sobre features;
- `train_e2_dinov3_last_block.py`: ajuste del último bloque del backbone;
- `evaluate_e2_dinov3_last_block_checkpoint.py`: evaluación reproducible.

Los experimentos reciben directorios inmutables bajo `outputs/e2/`. Sólo
`outputs/e2/results_summary.yaml` se publica como resumen curado.

Documentación útil:

- `docs/experiments/e2_dataset_taxonomy.md`;
- `docs/experiments/e2_dataset_expansion_v3.md`;
- `docs/experiments/e2_token_groupkfold_v1.md`;
- `docs/experiments/e2_expanded_dataset_models.md`.