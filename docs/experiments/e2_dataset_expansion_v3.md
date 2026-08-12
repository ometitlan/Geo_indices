# E2 Dataset Expansion V3

## Estado

Completada e integrada. El screening seleccionó 360 regiones y todas están
organizadas localmente con pares `naip.tif` + `nlcd_raw.tif`. El manifest
actual incorpora esas 360 regiones y alcanza 24,785 chips de 485 regiones.

Este documento conserva el diseño y el resultado del screening. La integración
y los modelos posteriores se resumen en `e2_expanded_dataset_models.md`.

## Motivo

La expansion V2 aumento el numero de chips, pero la diversidad real sigue
limitada por el numero de regiones/AOIs. Para entrenamiento debil, muchos chips
vecinos no equivalen a muchos ejemplos independientes: comparten geografia,
fecha NAIP, iluminacion, textura local y posibles errores de NLCD.

V3 cambia la estrategia:

1. Generar muchas AOIs candidatas pequenas.
2. Evaluarlas primero con NLCD 2021.
3. Seleccionar solo las que tengan suficiente proporcion de la clase objetivo.
4. Exportar NAIP + NLCD raw solo para las candidatas seleccionadas.

## Escala objetivo

Configuracion inicial:

```text
300 candidatas por clase para screening
60 regiones seleccionadas por clase
6 clases E2
360 regiones seleccionadas si hay suficiente soporte
```

Las AOIs son mas pequenas que en V2:

```text
half_size_deg = 0.0045
ventana completa ~= 0.009 grados
```

La intencion es subir regiones independientes, no inflar artificialmente el
numero de chips por region.

## Resultado Del Screening

CSV descargado:

```text
<directorio_descargas>/e2_expansion_v3_candidates_nlcd_screen.csv
```

Seleccion local:

```text
1800 candidatas evaluadas
360 regiones seleccionadas
60 regiones por clase
```

Resumen de calidad NLCD seleccionada:

| Clase | n | target_prop minimo | target_prop mediana | Dominante correcta |
|---|---:|---:|---:|---:|
| tree | 60 | 0.946 | 0.979 | 60/60 |
| low_vegetation | 60 | 1.000 | 1.000 | 60/60 |
| crop | 60 | 0.941 | 0.969 | 60/60 |
| barren | 60 | 0.989 | 1.000 | 60/60 |
| water | 60 | 1.000 | 1.000 | 60/60 |
| urban | 60 | 0.870 | 0.978 | 60/60 |

Catalogo seleccionado:

```text
configs/e2/e2_expansion_regions_v3_selected.json
```

Resumen CSV:

```text
outputs/e2/dataset_expansion/e2_expansion_v3_selected_summary.csv
```

Exportador NAIP + NLCD raw:

```text
scripts/gee/e2_export_expansion_regions_v3.js
```

## Archivos

Configuracion:

```text
configs/e2/e2_expansion_v3_screening.json
```

Generador del screening GEE:

```text
scripts/e2/generate_gee_e2_expansion_screening.py
```

Script GEE generado para screening:

```text
scripts/gee/e2_screen_expansion_v3_candidates.js
```

Selector local despues de descargar el CSV:

```text
scripts/e2/select_e2_expansion_candidates.py
```

Catalogo seleccionado esperado:

```text
configs/e2/e2_expansion_regions_v3_selected.json
```

Resumen tabular esperado:

```text
outputs/e2/dataset_expansion/e2_expansion_v3_selected_summary.csv
```

## Flujo

### 1. Generar el script de screening

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\generate_gee_e2_expansion_screening.py
```

### 2. Ejecutar screening en GEE

Pegar en Earth Engine:

```text
scripts/gee/e2_screen_expansion_v3_candidates.js
```

Ejecutar `Run`. En `Tasks`, lanzar la exportacion CSV. No se exportan imagenes
en este paso.

Salida esperada en Drive:

```text
HACK_E2_EXPANSION_V3_SCREEN/e2_expansion_v3_candidates_nlcd_screen.csv
```

### 3. Seleccionar candidatas localmente

Despues de descargar el CSV:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\select_e2_expansion_candidates.py --csv <ruta_csv>
```

Por defecto selecciona hasta 60 por clase. Los umbrales iniciales son:

| Clase | target_prop minimo |
|---|---:|
| tree | 0.70 |
| low_vegetation | 0.70 |
| crop | 0.70 |
| barren | 0.45 |
| water | 0.70 |
| urban | 0.70 |

`barren` usa umbral menor porque NLCD 31 suele estar mas fragmentado y es la
clase mas dificil de conseguir en cantidad.

### 4. Generar el exportador de imagenes

Cuando exista `configs/e2/e2_expansion_regions_v3_selected.json`:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\generate_gee_e2_expansion_export.py `
  --config configs\e2\e2_expansion_regions_v3_selected.json `
  --output scripts\gee\e2_export_expansion_regions_v3.js
```

### 5. Exportar NAIP + NLCD raw por lotes

Pegar en GEE:

```text
scripts/gee/e2_export_expansion_regions_v3.js
```

Cambiar:

```javascript
var ACTIVE_BATCH = "expansion_v3_01";
```

Cada lote tendra 12 regiones. Como cada region exporta `NAIP + NLCD raw`, eso
son 24 tareas por lote.

Salida esperada:

```text
HACK_E2_EXPANSION_V3_RAW/e0_<region>_naip.tif
HACK_E2_EXPANSION_V3_RAW/e0_<region>_nlcd_raw.tif
```

### 6. Organizar localmente

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e0\organize_gee_e0_exports.py --source <carpeta_descargada>
```

### 7. Reconstruir manifest

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\build_e2_multiclass_manifest.py --taxonomy e2_6class
```

## Decision

No descargar mas NAIP hasta tener el CSV de screening. La descarga cara debe
ocurrir solo despues de ver que las candidatas tienen soporte NLCD suficiente.
