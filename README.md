# Geo Indices

Predicción de indicadores regionales a partir de imágenes aéreas de alta
resolución. La línea activa asocia chips NAIP con tractos censales y estima la
tasa de pobreza ACS mediante representaciones DINOv3 congeladas.

La unidad estadística es el **tracto censal**, no el chip. Los chips son
observaciones visuales contenidas en un tracto y comparten una sola etiqueta
regional.

```text
NAIP RGB
  -> ventanas de 224 x 224 m dentro del tracto
  -> DINOv3 congelado: embedding de 384 dimensiones por chip
  -> agregación de una bolsa de chips del tracto
  -> regresión de pobreza ACS
```

## Estado actual

La base consolidada contiene:

- 694 tractos;
- 328 condados;
- 75,982 chips NAIP;
- 47 estados;
- embeddings DINOv3 `float16` de dimensión 384;
- split geográfico 555/70/69 tractos, agrupado por condado.

Está en curso una expansión independiente de 200 tractos pertenecientes a 200
condados nuevos. Su cuadrícula contiene 12,552 ventanas: 166 tractos alcanzan
64 chips y los demás conservan entre 48 y 63 por limitaciones geométricas. El
inventario STAC encontró cobertura NAIP para el 100% de las ventanas.

Los datos y la descarga permanecen locales. Git contiene únicamente código,
configuraciones, documentación y métricas compactas.

## Qué se conserva de las líneas anteriores

E2 estableció la base técnica que sigue siendo útil: taxonomía de seis clases,
validación geográfica, extracción de tokens DINOv3 y comparación de
arquitecturas para proporciones de cobertura terrestre.

| Línea E2 | Protocolo | Resultado | Uso actual |
|---|---|---:|---|
| Tokens DINOv3 | 5-fold geográfico, 78 regiones | MAE OOF 0.06435 | baseline espacial |
| Split-attention | 485 regiones | val MAE 0.04224 | cabeza eficiente sobre features |
| Último bloque DINOv3 entrenable | 485 regiones | val MAE 0.04134 | mejor resultado exploratorio E2 |

Los resultados de 485 regiones usan un test ya consultado y no justifican una
afirmación final sin un holdout nuevo. E1 fue absorbido como infraestructura
compartida y E3 fue retirado porque nunca pasó del diseño.

## Arquitecturas evaluadas para el índice regional

Todas reciben embeddings DINOv3 congelados. La función de costo se calcula una
vez por tracto contra su `poverty_rate` ACS.

| Arquitectura | Representación del tracto | Veredicto |
|---|---|---|
| Constante de train | media del objetivo en train | control obligatorio |
| Regresión lineal | media de embeddings | baseline interpretable |
| Lineal | media + desviación estándar | no mejoró validación |
| MLP 768 -> 128 -> 1 | media + desviación de todos los chips | sobreajuste |
| **Bagged MLP 768 -> 32 -> 1** | cuatro bolsas aleatorias, hasta 64 chips por bolsa | **modelo vigente** |
| Atención MIL de una cabeza | promedio ponderado aprendido | atención casi uniforme; no adoptada |

El bagged MLP usa cinco semillas, Huber sobre el objetivo estandarizado, mínimo
100 épocas y selección exclusivamente por validación. Alcanzó:

| Evaluación | MAE | Pearson |
|---|---:|---:|
| Validación, media de cinco semillas | 0.07974 | 0.48975 |
| Test exploratorio | 0.07372 | 0.38083 |

La caída de Pearson confirma que el límite principal es el número y la
diversidad de tractos independientes, no añadir una cabeza más compleja.

## Manejo de datos

```text
data/raw/                  fuentes y píxeles locales
  e4/census_2022/          ACS y TIGER/Line
  e4/expansion_v1/         caché STAC y JPEG de la expansión

data/processed/            tablas, manifests, auditorías y features
  e4/expansion_v1/         selección y plan de 200 tractos
  e4/features/             embeddings DINOv3 y agregados

outputs/                    checkpoints, predicciones, métricas y figuras
models/                     pesos locales del backbone
configs/                    parámetros y asignaciones reproducibles
```

`data/**`, `outputs/**`, pesos, PDFs y notebooks ejecutados están excluidos de
Git. No se debe usar `git add -f` para incorporarlos.

### Reglas de integridad

1. ACS 2022 `B17001` define `poverty_rate = población bajo pobreza / universo`.
2. TIGER/Line 2022 aporta el `tract_geoid` y la geometría.
3. Cada ventana debe quedar al menos 90% dentro del tracto.
4. Las ventanas no se solapan y un tracto usa un solo año NAIP.
5. La extracción DINOv3 es congelada y no usa el objetivo.
6. El split se construye después de integrar todos los tractos.
7. Un condado completo pertenece a train, validation o test, nunca a varios.
8. Normalizadores de features y objetivo se ajustan exclusivamente con train.
9. La expansión invalida el split anterior: debe construirse uno nuevo.

## Continuar desde el estado actual

### 1. Comprobar la descarga de la expansión

```powershell
(Get-ChildItem data\raw\e4\expansion_v1\naip_chips -Recurse -Filter *.jpg).Count
```

El total esperado es `12,552`. La descarga es reanudable:

```powershell
C:/ProgramData/Anaconda3/envs/pytorch/python.exe scripts/e4/download_e4_naip_chips.py `
  --inventory data/processed/e4/expansion_v1/naip_stac_inventory.jsonl `
  --output-root data/raw/e4/expansion_v1/naip_chips `
  --output-manifest data/processed/e4/expansion_v1/naip_download_manifest.jsonl `
  --output-audit data/processed/e4/expansion_v1/naip_download_audit.json `
  --workers 2
```

### 2. Auditar antes de entrenar

Comprobar integridad JPEG, brillo, contraste, duplicados y una muestra visual.
El notebook fuente es
[`notebooks/02_e4_spatial_index_audit.ipynb`](notebooks/02_e4_spatial_index_audit.ipynb).
No se deben extraer embeddings hasta aprobar este control.

### 3. Integrar la expansión

La siguiente tarea de código es unir el manifiesto existente con
`expansion_v1`, validar que no se repitan `tract_geoid`, `county_geoid` ni
rutas, y congelar un nuevo manifiesto canónico. No se reutiliza el split
555/70/69.

### 4. Extraer embeddings

```bash
python scripts/e4/extract_e4_naip_pooler.py \
  --manifest <nuevo_manifest_de_chips.jsonl> \
  --output-dir <nuevo_directorio_de_features> \
  --batch-size 64 \
  --device cuda
```

### 5. Reconstruir split y controles

Actualizar las rutas de
[`configs/e4/e4_naip_county_split_seed42.json`](configs/e4/e4_naip_county_split_seed42.json)
y ejecutar:

```bash
python scripts/e4/build_e4_county_split.py
python scripts/e4/aggregate_e4_naip_tract_features.py
python scripts/e4/run_e4_naip_tract_comparison.py --check-only
```

### 6. Reentrenar el modelo vigente

Actualizar las rutas en
[`configs/e4/e4_naip_bagged_mlp_v1.json`](configs/e4/e4_naip_bagged_mlp_v1.json)
y ejecutar:

```bash
python scripts/e4/train_e4_naip_bagged_mlp.py --check-only
python scripts/e4/train_e4_naip_bagged_mlp.py \
  --config configs/e4/e4_naip_bagged_mlp_v1.json
```

El test nuevo sólo se abre después de congelar arquitectura, semillas y regla
de checkpoint usando train/validation.

## Instalación

```bash
conda env create -f environment.yml
conda activate agro-vit
pip install -r scripts/e4/requirements.txt
```

Los pesos DINOv3 se colocan localmente en:

```text
models/dinov3/dinov3-ViT-L14-tiny/
```

## Estructura pública

```text
configs/e2/       configuración de la base de cobertura terrestre
configs/e4/       split, controles y bagged MLP regional
scripts/e0/       organización inicial de exportaciones
scripts/e2/       pipeline DINOv3 de proporciones de cobertura
scripts/e4/       adquisición regional, features y modelos de pobreza
scripts/gee/      exportaciones de Google Earth Engine
src/              componentes compartidos de datos, modelos y pérdidas
docs/             método E4 y evidencia técnica seleccionada de E2
notebooks/        inspecciones reproducibles sin datos pesados
```

## Documentación

- [`docs/e4_geo_indices_method.md`](docs/e4_geo_indices_method.md): definición metodológica, datos y límites de E4.
- [`docs/experiments/e2_dataset_taxonomy.md`](docs/experiments/e2_dataset_taxonomy.md): taxonomía de seis clases.
- [`docs/experiments/e2_token_groupkfold_v1.md`](docs/experiments/e2_token_groupkfold_v1.md): validación geográfica E2.
- [`docs/experiments/e2_expanded_dataset_models.md`](docs/experiments/e2_expanded_dataset_models.md): expansión a 485 regiones.
- [`scripts/e4/README.md`](scripts/e4/README.md): referencia técnica de comandos E4.

## Limitaciones

- La pobreza ACS es una propiedad regional y no una etiqueta visual por chip.
- Correlación no implica causalidad ni permite inferencias individuales.
- NAIP y ACS no siempre representan exactamente el mismo año.
- El test actual de 69 tractos ya es exploratorio.
- La expansión de tractos debe evaluarse con un holdout por condado nuevo.

## Autores

- Leonardo Jiménez Martínez (`metamatematico`)
- Mario Mercado Sánchez (`ometitlan`)

Licencia MIT. Véase [`LICENSE`](LICENSE).