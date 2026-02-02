# HACK Spectral Unmixing - Guia de Inicio

## Flujo de Trabajo con Google Earth Engine

Este proyecto usa **Google Earth Engine (GEE)** como plataforma central para integrar:
- **Sentinel-2** (10m) - Entrada multiespectral
- **NAIP** (1m) - Referencia visual alta resolución
- **NLCD 2021** (30m) - Etiquetas de cobertura (ground truth)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              PIPELINE COMPLETO                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  FASE 1: GOOGLE EARTH ENGINE                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. Ejecutar scripts/gee_classification.js en GEE Code Editor       │   │
│  │  2. Filtrar Sentinel-2 por fechas y nubes                           │   │
│  │  3. Cargar NAIP y NLCD alineados al AOI                             │   │
│  │  4. Entrenar clasificador Random Forest                             │   │
│  │  5. Exportar GeoTIFFs a Google Drive                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    ↓                                        │
│  FASE 2: DESCARGA Y ORGANIZACIÓN                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. Descargar archivos de Google Drive                              │   │
│  │  2. Ejecutar: python scripts/download_from_gee.py --organize        │   │
│  │  3. Los datos se organizan automáticamente en data/raw/             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    ↓                                        │
│  FASE 3: ENTRENAMIENTO DEEPSET (PyTorch)                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. python scripts/prepare_dataset.py                               │   │
│  │  2. python scripts/train.py                                         │   │
│  │  3. python scripts/evaluate.py                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Paso 1: Configurar Google Earth Engine

### 1.1 Crear cuenta en GEE (si no tienes)
```
https://earthengine.google.com/signup/
```

### 1.2 Abrir el Code Editor
```
https://code.earthengine.google.com/
```

### 1.3 Ejecutar el script de clasificación
1. Abrir el archivo: `scripts/gee_classification.js`
2. Copiar TODO el contenido
3. Pegar en el GEE Code Editor
4. Hacer clic en **Run**

### 1.4 Iniciar las exportaciones
1. Ir a la pestaña **Tasks** (arriba a la derecha)
2. Hacer clic en **RUN** en cada tarea:
   - `Sentinel2_Mosaic_SanJoaquin`
   - `Classification_RF_SanJoaquin`
   - `NLCD_4Classes_SanJoaquin`
   - `NAIP_Subregion_SanJoaquin`
   - `Training_Samples_SanJoaquin`

### 1.5 Esperar a que terminen
- Las tareas tardan **10-30 minutos**
- Estado cambia de `RUNNING` → `COMPLETED`

---

## Paso 2: Descargar de Google Drive

### 2.1 Ir a Google Drive
```
https://drive.google.com/
```

### 2.2 Buscar la carpeta
```
HACK_SpectralUnmixing/
```

### 2.3 Descargar estos archivos
| Archivo | Descripción | Requerido |
|---------|-------------|-----------|
| `sentinel2_mosaic.tif` | Mosaico Sentinel-2 (6 bandas) | Sí |
| `nlcd_4classes.tif` | NLCD remapeado a 4 clases | Sí |
| `naip_subregion.tif` | NAIP alta resolución | Sí |
| `classification_rf.tif` | Clasificación Random Forest | Opcional |
| `training_samples.csv` | Muestras de entrenamiento | Opcional |

---

## Paso 3: Organizar los Datos

### Opción A: Automático (recomendado)
Descargar archivos a tu carpeta de Descargas, luego ejecutar:
```bash
python scripts/download_from_gee.py --organize
```

### Opción B: Manual
Copiar los archivos a estas ubicaciones:
```
hack_spectral_unmixing/
└── data/
    └── raw/
        ├── sentinel2/
        │   └── sentinel2_mosaic.tif
        ├── naip/
        │   └── naip_subregion.tif
        ├── nlcd/
        │   └── nlcd_4classes.tif
        └── gee_exports/
            ├── classification_rf.tif
            └── training_samples.csv
```

### Verificar estado
```bash
python scripts/download_from_gee.py --status
```

---

## Paso 4: Preparar Dataset

```bash
python scripts/prepare_dataset.py
```

Esto extrae bags de patches para el modelo DeepSet.

---

## Paso 5: Entrenar Modelo

```bash
python scripts/train.py --epochs 50 --batch-size 32
```

---

## Paso 6: Evaluar Resultados

```bash
python scripts/evaluate.py
```

---

## Estructura del Proyecto

```
C:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig\hack_spectral_unmixing\hack_spectral_unmixing\
├── data/
│   ├── raw/
│   │   ├── sentinel2/          <- sentinel2_mosaic.tif
│   │   ├── naip/               <- naip_subregion.tif
│   │   ├── nlcd/               <- nlcd_4classes.tif
│   │   └── gee_exports/        <- classification_rf.tif, training_samples.csv
│   └── processed/              <- Bags procesados
├── scripts/
│   ├── gee_classification.js   <- Script para GEE Code Editor
│   ├── download_from_gee.py    <- Organizar datos descargados
│   ├── prepare_dataset.py      <- Extraer bags
│   ├── train.py                <- Entrenar modelo
│   └── evaluate.py             <- Evaluar resultados
├── notebooks/
│   └── 02_gee_integration.ipynb <- Notebook Python para GEE
├── models/
│   └── deepset.py              <- Arquitectura DeepSet
└── configs/
    └── config.yaml             <- Configuración
```

---

## Area de Estudio (AOI)

El script de GEE define un AOI en el **Valle de San Joaquín, California**:
- Coordenadas: `[-120.2, 36.6]` a `[-119.6, 37.1]`
- Incluye: zonas agrícolas, urbanas (Fresno), vegetación natural, agua

### 4 Clases de Cobertura

| Clase | Índice | Color | Descripción |
|-------|--------|-------|-------------|
| Vegetación | 0 | Verde | Bosques, cultivos, pasto |
| Suelo | 1 | Marrón | Terreno desnudo |
| Agua | 2 | Azul | Ríos, lagos |
| Urbano | 3 | Gris | Ciudades, carreteras |

---

## Comandos Rápidos

```bash
# Crear estructura de directorios
python scripts/download_from_gee.py --setup

# Ver instrucciones detalladas
python scripts/download_from_gee.py --instructions

# Organizar archivos descargados
python scripts/download_from_gee.py --organize

# Ver estado de datos
python scripts/download_from_gee.py --status

# Pipeline completo
python scripts/prepare_dataset.py
python scripts/train.py --epochs 50
python scripts/evaluate.py
```

---

## Resolución de Problemas

### Error: "No se encontraron archivos"
- Verificar que descargaste los archivos de Google Drive
- Verificar que están en la carpeta de Descargas o especificar con `--source`

### Error: "rasterio no instalado"
```bash
pip install rasterio
```

### Las exportaciones de GEE fallan
- Verificar que tienes espacio en Google Drive
- El AOI puede ser muy grande, reducir área

### No tengo cuenta de GEE
- Registrarse en: https://earthengine.google.com/signup/
- La aprobación puede tardar 1-2 días

---

## Siguiente Paso

```bash
python scripts/download_from_gee.py --setup
```

Luego seguir las instrucciones de GEE arriba.
