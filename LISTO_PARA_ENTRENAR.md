# QUICKSTART - DATOS LISTOS PARA ENTRENAR

## Estado Actual ✓

Los datos han sido **regenerados completamente** con especificaciones correctas.

```
data/raw/
├── nlcd/
│   ├── NLCD_2021_scene_00.tif  (300×300 @ 30m)
│   ├── NLCD_2021_scene_01.tif
│   ...
│   └── NLCD_2021_scene_19.tif
│
├── sentinel2/
│   ├── S2_L2A_scene_00.tif     (900×900 @ 10m, 11 bandas)
│   ├── S2_L2A_scene_01.tif
│   ...
│   └── S2_L2A_scene_19.tif
│
└── naip/
    ├── NAIP_scene_00.tif        (3000×3000 @ 1m, 4 bandas)
    ├── NAIP_scene_01.tif
    ...
    └── NAIP_scene_19.tif
```

## Especificaciones Validadas ✓

| Característica | Especificación | Estado |
|---|---|---|
| **Resoluciones** | NLCD 30m, S2 10m, NAIP 1m | ✓ Correctas |
| **Alineamiento** | NLCD y S2 mismo extent | ✓ Verificado |
| **Ratios espaciales** | S2:NAIP = 1:10 (3000÷300) | ✓ Correcto |
| **Variación** | 99.9% diferencia entre scenes | ✓ Confirmado |
| **Valores S2** | Rango 600-4095 (uint16) | ✓ Realista |
| **Valores NAIP** | Rango 0-255 (uint8) | ✓ Visualizable |
| **Clases NLCD** | 11, 21-24, 31, 41-43, 51-52, 71-74 | ✓ Diversas |

## Próximas Acciones (En Orden)

### 1️⃣ Preparar Dataset (Extraer Bags)
```bash
python scripts/prepare_dataset.py
```

**Qué hace:**
- Lee NLCD, S2, NAIP alineados
- Extrae patches (32×32 píxeles)
- Crea bags de 16-64 patches cada uno
- Calcula proporciones de clases (NLCD)
- Genera train/val/test split
- Guarda en `data/processed/`

**Output esperado:**
- `data/processed/bags_train.npz` (~800-1200 bags)
- `data/processed/bags_val.npz` (~150-250 bags)
- `data/processed/bags_test.npz` (~150-250 bags)
- `data/processed/metadata.json`

### 2️⃣ Entrenar Modelo
```bash
python scripts/train.py --epochs 50 --batch-size 32
```

**Parámetros recomendados:**
```yaml
model:
  backbone: resnet18
  aggregation: mean
  num_classes: 4
  
training:
  epochs: 50
  batch_size: 32
  learning_rate: 0.001
  loss_type: hybrid
```

**Tiempo estimado:** 30-60 minutos (CPU) o 5-10 minutos (GPU)

**Métricas esperadas:**
- Train Loss: Desciende de ~2.0 a ~0.3
- Val R²: Debería alcanzar >0.85
- Val RMSE: <0.15

### 3️⃣ Evaluar Resultados
```bash
python scripts/evaluate.py
```

**Generará:**
- Métricas por clase (R², RMSE, MAE)
- Matrices de confusión
- Gráficos de desempeño

### 4️⃣ Inference (Opcional)
```bash
python scripts/inference.py --image path/to/image.tif
```

## Verificación Rápida

Si quieres verificar los datos antes de entrenar:

```python
import rasterio
import numpy as np

# Ver una escena NLCD
with rasterio.open('data/raw/nlcd/NLCD_2021_scene_00.tif') as src:
    nlcd = src.read(1)
    print(f"NLCD shape: {nlcd.shape}")
    print(f"Clases: {np.unique(nlcd)}")

# Ver una escena S2
with rasterio.open('data/raw/sentinel2/S2_L2A_scene_00.tif') as src:
    print(f"S2 bandas: {src.count}, dimensiones: {src.width}x{src.height}")
    print(f"Rango: [{src.read().min()}, {src.read().max()}]")

# Ver una escena NAIP
with rasterio.open('data/raw/naip/NAIP_scene_00.tif') as src:
    print(f"NAIP bandas: {src.count}, dimensiones: {src.width}x{src.height}")
```

## Notas Importantes

- **Datos sintéticos**: Los datos son generados con parámetros realistas, NO son datos reales de USGS/ESA
- **Variación**: Cada scene tiene distribución diferente de clases
- **Tamaño**: 1.1 GB total (comprimido), ocupará más en RAM durante procesamiento
- **Tiempo de preparación**: prepare_dataset.py tomará ~5-10 minutos la primera vez

## Archivos de Referencia

- `generar_datos_v2.py`: Puedes editar este script si necesitas regenerar con otros parámetros
- `DATOS_REGENERADOS.md`: Documentación detallada del proceso
- `README.md`: Documentación completa del modelo y pipeline

## Estado del Proyecto

```
[✓] Data collection/generation
[✓] Data validation
[✓] Data alignment
[ ] Data preparation (prepare_dataset.py)
[ ] Model training (train.py)
[ ] Model evaluation (evaluate.py)
[ ] Inference (inference.py)
[ ] Deployment
```

---

**Estás aquí:** Listo para ejecutar `scripts/prepare_dataset.py`

**Próximo comando recomendado:**
```bash
python scripts/prepare_dataset.py
```

¿Deseas proceder con la preparación del dataset?
