# Guía Rápida HACK

Esta guía te llevará desde cero hasta tener un modelo entrenado en menos de 30 minutos.

---

## Requisitos Previos

```bash
# Verificar Python 3.9+
python --version

# Verificar GPU (opcional pero recomendado)
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## 1. Instalación (5 min)

```bash
# Clonar repositorio
git clone https://github.com/tu-usuario/hack_spectral_unmixing.git
cd hack_spectral_unmixing

# Crear entorno virtual
python -m venv venv

# Activar entorno
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt

# Verificar instalación
python check_integration.py
```

**Salida esperada**:
```
[OK] Python 3.9+
[OK] PyTorch instalado
[OK] CUDA disponible (GPU: NVIDIA RTX 3080)
[OK] Rasterio instalado
[OK] Estructura de directorios correcta
```

---

## 2. Obtener Datos (10 min)

### Opción A: Datos de ejemplo (rápido)

```bash
# Descargar dataset de prueba (~500 MB)
python scripts/download_sample_data.py
```

### Opción B: Datos reales (requiere credenciales)

```bash
# 1. Configurar credenciales
export COPERNICUS_USERNAME="tu_email"
export COPERNICUS_PASSWORD="tu_password"
export USGS_USERNAME="tu_usuario"
export USGS_PASSWORD="tu_password"

# 2. Descargar datos de California
python download_all_data.py --region california
```

### Verificar datos descargados

```bash
python -c "
import os
for folder in ['sentinel2', 'naip', 'nlcd']:
    path = f'data/raw/{folder}'
    files = os.listdir(path) if os.path.exists(path) else []
    print(f'{folder}: {len(files)} archivos')
"
```

---

## 3. Preparar Dataset (5 min)

```bash
# Extraer patches y calcular proporciones
python scripts/prepare_dataset.py \
    --input-dir data/raw \
    --output-dir data/processed \
    --patch-size 32 \
    --min-patches 16 \
    --max-patches 64
```

**Salida esperada**:
```
Procesando escenas...
  [1/20] scene_00: 245 bags extraídos
  [2/20] scene_01: 312 bags extraídos
  ...
Total: 5,420 bags
Guardando splits...
  Train: 3,794 bags (70%)
  Val: 813 bags (15%)
  Test: 813 bags (15%)
Dataset guardado en data/processed/
```

---

## 4. Entrenar Modelo (10 min para demo)

### Entrenamiento rápido (demo)

```bash
python scripts/train.py \
    --epochs 10 \
    --batch-size 32 \
    --lr 0.001
```

### Entrenamiento completo (producción)

```bash
python scripts/train.py \
    --config configs/config.yaml \
    --epochs 100 \
    --batch-size 64 \
    --checkpoint-dir checkpoints/
```

**Monitor de progreso**:
```
Epoch 1/10:
  Train Loss: 0.2341 | Val Loss: 0.1987 | Val R²: 0.72
Epoch 2/10:
  Train Loss: 0.1654 | Val Loss: 0.1423 | Val R²: 0.81
...
Epoch 10/10:
  Train Loss: 0.0821 | Val Loss: 0.0756 | Val R²: 0.89

Mejor modelo guardado: checkpoints/best_model.pt (R² = 0.89)
```

---

## 5. Evaluar Resultados

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --data data/processed
```

**Salida esperada**:
```
=== Resultados de Evaluación ===

Métricas Globales:
  R² Score:  0.887
  RMSE:      0.092
  MAE:       0.071

Por Clase:
  Vegetación: R² = 0.91, RMSE = 0.08
  Suelo:      R² = 0.85, RMSE = 0.11
  Agua:       R² = 0.93, RMSE = 0.06
  Urbano:     R² = 0.84, RMSE = 0.12

Gráficos guardados en: results/evaluation/
```

---

## 6. Usar el Modelo Entrenado

### Predicción sobre una imagen

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image data/raw/naip/mi_imagen.tif \
    --output results/prediccion.tif
```

### Predicción desde Python

```python
import torch
from models.deepset import DeepSetModel

# Cargar modelo
model = DeepSetModel(input_channels=4, num_classes=4)
checkpoint = torch.load("checkpoints/best_model.pt")
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Preparar datos (ejemplo)
import numpy as np
patches = np.random.rand(1, 16, 4, 32, 32).astype(np.float32)
patches_tensor = torch.from_numpy(patches)
mask = torch.ones(1, 16)

# Predecir
with torch.no_grad():
    proportions = model(patches_tensor, mask)

print(f"Vegetación: {proportions[0,0]:.1%}")
print(f"Suelo:      {proportions[0,1]:.1%}")
print(f"Agua:       {proportions[0,2]:.1%}")
print(f"Urbano:     {proportions[0,3]:.1%}")
```

---

## Resumen de Comandos

| Paso | Comando | Tiempo |
|------|---------|--------|
| Verificar | `python check_integration.py` | 10s |
| Datos demo | `python scripts/download_sample_data.py` | 5 min |
| Preparar | `python scripts/prepare_dataset.py` | 2 min |
| Entrenar | `python scripts/train.py --epochs 10` | 10 min |
| Evaluar | `python scripts/evaluate.py` | 1 min |
| Predecir | `python scripts/inference.py --image X` | 30s |

---

## Problemas Comunes

### Error: CUDA out of memory

```bash
# Reducir batch size
python scripts/train.py --batch-size 16
```

### Error: No module named 'rasterio'

```bash
pip install rasterio
# En Windows, puede requerir:
conda install -c conda-forge rasterio
```

### Error: Datos no alineados

```bash
python scripts/validate_and_align_data.py
```

### Modelo no converge (loss no baja)

```bash
# Probar learning rate menor
python scripts/train.py --lr 0.0001

# O usar scheduler
python scripts/train.py --scheduler plateau
```

---

## Siguiente Paso

Para una comprensión más profunda de la arquitectura, consulta:
- [Arquitectura del Modelo](arquitectura.md)
- [Ejemplos de Uso](../examples/)
