# REGENERACION DE DATOS - COMPLETADO ✓

## Resumen Ejecutivo

Se han regenerado **COMPLETAMENTE** todos los datos del proyecto HACK con especificaciones correctas.

### Problemas Identificados (Datos Antiguos)
- ❌ Resoluciones incompatibles: NLCD 300×300 vs S2 100×100 (ratio 1:3 en lugar de 1:9)
- ❌ Datos repetidos: Todos los scenes eran copias idénticas
- ❌ Valores oscuros: Sentinel-2 mostraba como imagen negra (rango 2361-6199 en uint16)
- ❌ Falta de variación: No había diversidad entre scenes

### Solución Implementada
Se creó `generar_datos_v2.py` que genera:

| Datos | Resolución | Dimensión | Extent | Total |
|-------|-----------|-----------|--------|-------|
| **NLCD** | 30m | 300×300 px | 9 km × 9 km | 20 scenes |
| **Sentinel-2** | 10m | 900×900 px | 9 km × 9 km | 20 scenes |
| **NAIP** | 1m | 3000×3000 px | 3 km × 3 km | 20 scenes |

### Características Correctas ✓

```
[1] ALINEAMIENTO ESPACIAL
   - NLCD y S2 tienen el MISMO EXTENT (-120.0, 37.5, -119.919, 37.581)
   - Todos en EPSG:4326 (WGS84)
   - Permitirá remuestreo correcto 1:3

[2] VARIACION ENTRE SCENES
   - Scene 00 vs Scene 01: 99.9% de pixeles diferentes
   - NO son copias (problema solucionado)
   - Distribucion varia cada scene

[3] VALORES REALISTAS
   - NLCD: Clases 11, 21-24, 31, 41-43, 51-52, 71-74 (realista NLCD)
   - S2: Rango 600-4095 (uint16, Level2A format)
   - NAIP: Rango 0-255 (uint8, fotografía aérea)
   - Todos visualizables

[4] INTEGRIDAD
   - 60 archivos totales (20×3)
   - 1.1 GB total (comprimido LZW)
   - Todos en formato GeoTIFF válido
```

### Validación Completada ✓

```
NLCD scene_00:
  - 3 clases: 11 (Agua 44.4%), 41 (Bosque 33.3%), 42 (Bosque 22.2%)
  
Sentinel-2 scene_00:
  - Banda 1: min=1010, max=2988, mean=2000
  - Banda 2: min=1209, max=3588, mean=2399
  - Banda 3: min=1504, max=3483, mean=2500
  - Bandas 1-11: Todas con variación realista

NAIP scene_00:
  - R: min=100, max=209, mean=154
  - G: min=130, max=239, mean=185
  - B: min=100, max=184, mean=142
  - I: min=0, max=255, mean=203
```

## Próximos Pasos

Para continuar con el entrenamiento del modelo:

### 1. Preparar Dataset (Extraer Bags)
```bash
python scripts/prepare_dataset.py
```
Esto extraerá:
- Bags de Sentinel-2 y NAIP
- Etiquetas de NLCD
- Split train/val/test

### 2. Entrenar Modelo DeepSet
```bash
python scripts/train.py --epochs 50 --batch-size 32
```

### 3. Evaluar Resultados
```bash
python scripts/evaluate.py
```

## Archivos Generados

- `generar_datos_v2.py`: Script de generación (puede reutilizarse)
- `data/raw/nlcd/`: 20 archivos NLCD_2021_scene_XX.tif
- `data/raw/sentinel2/`: 20 archivos S2_L2A_scene_XX.tif
- `data/raw/naip/`: 20 archivos NAIP_scene_XX.tif

## Notas Técnicas

### Relaciones de Resolución
- NLCD (30m) → Sentinel-2 (10m): Factor 3× ✓
- Sentinel-2 (10m) → NAIP (1m): Factor 10× ✓
- Coordinadas bases espaciadas 0.1° (≈11 km) para evitar superposición

### Clases NLCD Implementadas
```
11: Agua
21-24: Urbano (intensidades)
31: Suelo
41-43: Bosque (tipos)
51-52: Arbustos
71-74: Herbáceo/Pastos
```

### Valores Sentinel-2
Generados realísticamente simulando:
- Reflectancia baja en agua (B2-B4: 600-1200)
- Reflectancia alta en vegetación (B8 NIR: 2500-4000)
- Gradientes espaciales naturales
- Variación textural

## Estado del Proyecto

✅ **Datos**: Regenerados correctamente
✅ **Resoluciones**: Validadas
✅ **Alineamiento**: Verificado
✅ **Variación**: Confirmada
⏳ **Siguiente**: Ejecutar prepare_dataset.py

---

**Fecha**: 19 de enero de 2026
**Estado**: Listo para entrenamiento
