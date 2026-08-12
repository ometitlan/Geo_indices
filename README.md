# HACK Spectral Unmixing

Investigación de desmezcla de coberturas terrestres con supervisión débil. El
proyecto usa imágenes aéreas NAIP de alta resolución como entrada y
proporciones derivadas de NLCD como supervisión, sin requerir etiquetas
pixel a pixel.

La implementación actual utiliza un backbone DINOv3 ViT y estudia si sus
tokens espaciales pueden explicar la composición de cada chip de 224 × 224
píxeles en seis clases:

```text
tree, low_vegetation, crop, barren, water, urban
```

## Panorama actual

| Etapa | Objetivo | Estado |
|---|---|---|
| E0 | Exportar NAIP/NLCD y comprobar alineación espacial | Completada |
| E1 | Baseline de proporciones por chip con cuatro clases | Completada como referencia exploratoria |
| E2 | Taxonomía multiclase, expansión geográfica y modelos con tokens DINOv3 | En desarrollo avanzado |
| E3 | Predicción densa y superresolución débilmente supervisada | Diseñada, aún no implementada |

E2 es la etapa activa. La base local actual contiene 24,785 chips de 485
regiones. De ellas, 360 proceden de la expansión V3 seleccionada mediante un
screening previo de NLCD. Los datos crudos, manifests generados, features y
checkpoints no forman parte del repositorio.

## Resultado de referencia

La primera evaluación geográfica E2 sobre 78 regiones empleó cinco folds y un
modelo token-only:

| Métrica OOF | Valor |
|---|---:|
| MAE | 0.06435 |
| RMSE | 0.18209 |
| Pearson macro | 0.78865 |
| Accuracy de clase dominante | 0.81311 |

Las clases más estables fueron `water` y `urban`; los principales problemas
fueron `barren`, `tree` y los chips mixtos. Las ablaciones posteriores
mostraron que el contexto global mejora ligeramente el promedio, pero puede
reducir la diversidad token-level necesaria para explicar mezclas.

Con la base expandida de 485 regiones, el mejor checkpoint exploratorio hasta
ahora corresponde a DINOv3 con el último bloque entrenable:

| Split geográfico 80/10/10, seed 42 | MAE | Pearson macro |
|---|---:|---:|
| Validación | 0.04134 | 0.90094 |
| Test exploratorio | 0.04549 | 0.91151 |

Este resultado no es todavía una conclusión final: falta repetir la evaluación
con múltiples semillas o GroupKFold sobre la base expandida y reservar regiones
nunca consultadas para una evaluación final. El resumen compacto versionado
está en [`outputs/e2/results_summary.yaml`](outputs/e2/results_summary.yaml) y
la interpretación completa en [`docs/experiments/`](docs/experiments/).

## Flujo del proyecto

```text
Google Earth Engine
  └─ NAIP RGB + NLCD raw
       └─ chips 224 × 224 y proporciones por chip
            └─ DINOv3 ViT
                 ├─ features globales
                 ├─ tokens espaciales 14 × 14
                 └─ CLS + 4 register tokens
                      └─ cabeza de proporciones
                           └─ evaluación geográfica
```

NLCD es supervisión agregada y no ground truth espacial de alta resolución.
Por ello, el acuerdo de tokens no debe interpretarse como exactitud de
segmentación. Esa validación independiente corresponde a E3.

## Estructura

```text
configs/              configuraciones y splits reproducibles
data/                 datos locales; Git conserva solo su README
docs/experiments/     bitácora, decisiones y figuras seleccionadas
models/dinov3/        metadatos del backbone; pesos locales ignorados
notebooks/            inspección visual y análisis exploratorio
outputs/              artefactos locales; Git conserva solo resúmenes
scripts/e0/           organización y validación inicial
scripts/e1/           baseline chip-level
scripts/e2/           dataset, features, entrenamiento y evaluación
scripts/e3/           espacio reservado para predicción densa
scripts/gee/          exportaciones para Google Earth Engine
src/                  componentes reutilizables de datos, modelos y métricas
```

## Instalación

Se recomienda Conda:

```bash
conda env create -f environment.yml
conda activate agro-vit
```

Los pesos DINOv3 deben colocarse localmente en:

```text
models/dinov3/dinov3-ViT-L14-tiny/
```

Los archivos `*.safetensors` están excluidos de Git. El acceso y la licencia
del modelo deben gestionarse por separado.

## Reproducción por etapas

### E0: organizar exportaciones de Earth Engine

El script de exportación inicial está en
[`scripts/gee/e0_export_naip_nlcd.js`](scripts/gee/e0_export_naip_nlcd.js).
Después de descargar los GeoTIFF:

```bash
python scripts/e0/organize_gee_e0_exports.py --source <directorio_descargas>
```

La estructura local esperada es:

```text
data/raw/e0/<region>/naip.tif
data/raw/e0/<region>/nlcd_raw.tif
```

### E2: construir y auditar el manifest

```bash
python scripts/e2/build_e2_multiclass_manifest.py --taxonomy e2_6class
python scripts/e2/audit_e2_manifest.py
python scripts/e2/create_e2_region_split.py
```

### E2: extraer tokens DINOv3

```bash
python scripts/e2/extract_e2_token_features.py --device cuda
python scripts/e2/extract_e2_special_tokens.py --device cuda
```

### E2: entrenar la cabeza split-attention

```bash
python scripts/e2/train_e2_split_attention_head.py \
  --experiment-name <nombre_unico> \
  --epochs 50 \
  --balanced-sampler \
  --device cuda
```

### E2: ajustar el último bloque de DINOv3

```bash
python scripts/e2/train_e2_dinov3_last_block.py \
  --experiment-name <nombre_unico> \
  --epochs 100 \
  --balanced-sampler \
  --device cuda
```

Cada experimento escribe en un directorio inmutable bajo `outputs/e2/`. Los
resultados completos permanecen locales; solo se publica el resumen curado.

## Documentación clave

- [`docs/experiments/README.md`](docs/experiments/README.md): índice y estado de experimentos.
- [`docs/experiments/e2_dataset_taxonomy.md`](docs/experiments/e2_dataset_taxonomy.md): taxonomías derivadas de NLCD.
- [`docs/experiments/e2_token_groupkfold_v1.md`](docs/experiments/e2_token_groupkfold_v1.md): baseline token-level con cinco folds.
- [`docs/experiments/e2_global_block_ablation_e50.md`](docs/experiments/e2_global_block_ablation_e50.md): ablación del contexto global.
- [`docs/experiments/e2_expanded_dataset_models.md`](docs/experiments/e2_expanded_dataset_models.md): base de 485 regiones y corridas recientes.
- [`docs/experiments/e3_dense_superresolution.md`](docs/experiments/e3_dense_superresolution.md): alcance previsto para E3.

## Política de versionado

El repositorio incluye código, configuraciones, documentación, notebooks sin
salidas y métricas compactas. Permanecen locales:

- GeoTIFF y demás datos crudos;
- manifests y arrays de features;
- pesos DINOv3 y checkpoints;
- predicciones, logs y snapshots de cada corrida;
- artículos, reportes y presentaciones PDF;
- figuras regenerables dentro de `outputs/`.

No se debe usar `git add -f` para incorporar estos artefactos.

## Limitaciones y siguiente paso

1. Repetir los modelos recientes con GroupKFold o múltiples semillas sobre las
   485 regiones.
2. Mantener un conjunto geográfico final nunca consultado.
3. Evaluar por separado chips puros y mixtos.
4. Añadir validación espacial independiente antes de afirmar segmentación.
5. Implementar E3 con baselines CNN/U-Net y un decoder de tokens DINOv3.

## Autores

- Leonardo Jiménez Martínez (`metamatematico`)
- Mario Mercado Sánchez (`ometitlan`)

Distribuido bajo la licencia MIT. Véase [`LICENSE`](LICENSE).
