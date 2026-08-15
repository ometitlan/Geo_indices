# Configuraciones E2

Sólo se conservan configuraciones de la taxonomía de seis clases, splits
geográficos y expansión V3.

- `e2_6class_reference_split.json`: regiones excluidas durante GroupKFold.
- `e2_6class_region_split_80_10_10_seed42.json`: split exploratorio expandido.
- `e2_expansion_v3_screening.json`: parámetros de screening en Earth Engine.
- `e2_expansion_regions_v3_selected.json`: 360 regiones seleccionadas.

Flujo V3:

```powershell
python scripts/e2/generate_gee_e2_expansion_screening.py
python scripts/e2/select_e2_expansion_candidates.py --csv <screening.csv>
python scripts/e2/generate_gee_e2_expansion_export.py `
  --config configs/e2/e2_expansion_regions_v3_selected.json
```

Los argumentos efectivos de cada entrenamiento se guardan también dentro de su
corrida local en `outputs/e2/`.