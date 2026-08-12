# E2 Dataset Expansion V2

## Estado

Preparado para exportacion en Google Earth Engine.

## Motivo

Los experimentos token-level muestran que la arquitectura aprende con senal
debil, pero el dataset sigue pequeno en diversidad visual. El problema no es
solo balance de clases: una misma etiqueta NLCD puede verse muy distinta por
geografia, humedad, suelo, fenologia, textura y contexto vecino.

Ejemplo: `barren` en Texas, Nevada, Utah y Nueva York puede ser la misma clase
para NLCD, pero no es la misma distribucion visual para NAIP/DINOv3.

## Decision

Crear una expansion controlada por catalogo JSON, no por edicion manual del
script GEE.

Catalogo:

```text
configs/e2/e2_expansion_regions_v2.json
```

Generador:

```text
scripts/e2/generate_gee_e2_expansion_export.py
```

Script GEE generado:

```text
scripts/gee/e2_export_expansion_regions.js
```

## Cobertura inicial

La primera tanda proponia 48 AOIs, 8 por clase. Tras la descarga se descarto
`water_pacific_coast_or` porque fallo repetidamente el NAIP, asi que V2 queda
con 47 regiones completas:

| Clase | Regiones nuevas | Intencion |
|---|---:|---|
| tree | 8 | Bosques humedos, secos, coniferas, mixtos y pino bajo. |
| low_vegetation | 8 | Pradera, shrubland arido, chaparral y vegetacion herbacea humeda. |
| crop | 8 | Row crop, irrigado arido, arroz, cana, delta y campos del norte. |
| barren | 8 | Badlands, arcillas, volcanico oscuro, lava, cantera, arena humeda y yeso. |
| water | 7 | Rios, embalses, lagos claros y agua de marisma. |
| urban | 8 | Urbano arido, humedo, industrial, suburbano, arbolado y con relieve. |

Los lotes se balancean automaticamente: cada `expansion_v2_XX` contiene 12
regiones, dos por clase.

## Exportacion

Generar o regenerar el JS:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\generate_gee_e2_expansion_export.py
```

En Earth Engine:

```javascript
var ACTIVE_BATCH = 'expansion_v2_01';
```

Lotes disponibles:

```text
expansion_v2_01
expansion_v2_02
expansion_v2_03
expansion_v2_04
```

Por defecto:

```javascript
var EXPORT_NAIP = true;
var EXPORT_NLCD4 = false;
var EXPORT_NLCD_RAW = true;
```

Esto produce:

```text
e0_<region>_naip.tif
e0_<region>_nlcd_raw.tif
```

`nlcd.tif` colapsado es opcional. Para E2, `nlcd_raw.tif` es el archivo que
permite reconstruir `e2_6class`, `e2_8class`, variantes de barren u otras
taxonomias sin reexportar desde GEE.

## Organizacion local

Despues de descargar los GeoTIFFs:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e0\organize_gee_e0_exports.py --source <download_folder>
```

El organizador acepta pares `naip + nlcd_raw`, por lo que no exige
`nlcd.tif`.

Luego reconstruir manifest:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\build_e2_multiclass_manifest.py --taxonomy e2_6class
```

Despues auditar abundancia por clase y region antes de volver a extraer
features.

## Criterio de uso

No asumimos que cada AOI sera perfecto. El punto de esta expansion es capturar
diversidad y despues filtrar con NLCD raw localmente.

Despues de organizar los datos hay que revisar:

- Regiones sin NAIP reciente o con mosaicos malos.
- Regiones donde NLCD no contiene la clase esperada.
- Regiones dominadas por otra clase.
- Duplicacion visual excesiva entre AOIs.

Si una region falla, se deja documentada y se reemplaza en el catalogo JSON.
