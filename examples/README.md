# Ejemplos de Uso HACK

Esta carpeta contiene ejemplos prácticos para aprender a usar el modelo HACK.

## Contenido

| Archivo | Descripción | Dependencias |
|---------|-------------|--------------|
| `01_entrenamiento_basico.py` | Entrenar modelo con datos sintéticos | PyTorch |
| `02_inferencia_imagen.py` | Usar modelo entrenado para predicción | PyTorch, rasterio (opcional) |
| `03_visualizacion.py` | Visualizar resultados con gráficos | matplotlib |

## Ejecución Rápida

```bash
# 1. Entrenamiento básico (sin datos reales)
python examples/01_entrenamiento_basico.py

# 2. Inferencia (modo demo)
python examples/02_inferencia_imagen.py --demo

# 3. Visualización
python examples/03_visualizacion.py
```

## Ejemplo 1: Entrenamiento Básico

Muestra el flujo completo de entrenamiento:
- Creación de datos sintéticos
- Configuración del modelo DeepSet
- Loop de entrenamiento
- Evaluación con R²
- Guardado de checkpoint

```bash
python examples/01_entrenamiento_basico.py
```

**Salida esperada**:
```
Dispositivo: cuda
Generando datos sintéticos...
Train samples: 400
Val samples: 100

Creando modelo DeepSet...
Parámetros entrenables: 11,432,068

==================================================
ENTRENAMIENTO
==================================================
Epoch 01/20 | Train Loss: 0.2341 | Val Loss: 0.1987 | Val R²: 0.72
Epoch 02/20 | Train Loss: 0.1654 | Val Loss: 0.1423 | Val R²: 0.81
...
```

## Ejemplo 2: Inferencia

Dos modos de uso:

### Modo Demo (sin archivos)
```bash
python examples/02_inferencia_imagen.py --demo
```

### Con imagen real
```bash
python examples/02_inferencia_imagen.py \
    --checkpoint checkpoints/best_model.pt \
    --image data/raw/naip/imagen.tif \
    --output resultado.npy
```

**Características**:
- Predicción de patch individual
- Predicción de bag de patches
- Procesamiento de imagen GeoTIFF completa
- Verificación de invariancia a permutaciones

## Ejemplo 3: Visualización

Genera visualizaciones profesionales:

```bash
python examples/03_visualizacion.py
```

**Gráficos generados**:
- `demo_proporciones.png`: Mapa de proporciones por clase + composición RGB
- `demo_histogramas.png`: Distribución de valores por clase
- `demo_perfil.png`: Perfil/transecto de proporciones
- `demo_comparacion.png`: Comparación predicción vs real

## Uso Programático

### Cargar modelo entrenado

```python
import torch
from models.deepset import DeepSetModel

# Cargar
model = DeepSetModel(input_channels=4, num_classes=4)
checkpoint = torch.load('checkpoints/best_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Predecir
patches = torch.randn(1, 16, 4, 32, 32)  # Bag de 16 patches
mask = torch.ones(1, 16)
with torch.no_grad():
    proportions = model(patches, mask)
print(proportions)  # [vegetación, suelo, agua, urbano]
```

### Procesar imagen

```python
from examples.e02_inferencia_imagen import HACKPredictor

predictor = HACKPredictor('checkpoints/best_model.pt')
prop_map, metadata = predictor.predict_image('imagen.tif')
print(f"Mapa: {prop_map.shape}")  # (H, W, 4)
```

### Visualizar resultados

```python
from examples.e03_visualizacion import visualizar_proporciones
import numpy as np

prop_map = np.load('resultado.npy')
visualizar_proporciones(prop_map, save_path='mapa.png')
```

## Requisitos

```bash
# Mínimos
pip install torch torchvision numpy

# Para imágenes GeoTIFF
pip install rasterio

# Para visualización
pip install matplotlib
```
