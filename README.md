# HACK Spectral Unmixing

Sistema de **Unmixing Espectral Débilmente Supervisado** para clasificación de coberturas terrestres en USA usando arquitectura **DeepSet**.

## Descripci贸n

**HACK** (Hardware Affordable Cost-effective Knowledge) entrena un modelo que aprende a clasificar coberturas de suelo usando **solo proporciones agregadas** (sin etiquetas a nivel de píxel), lo cual es significativamente más económico que la supervisión tradicional.

### Características Principales

- **Supervisión débil**: Solo requiere proporciones de clases, no etiquetas pixel-level
- **DINOv2 + DeepSet**: Backbone DINOv2 ViT-B/14 (frozen) + MLP entrenado con solo 371K parámetros
- **Datos de Google Earth Engine**: NAIP (1m, RGBI) + NLCD (30m, cobertura terrestre)
- **4 clases de cobertura**: Vegetación, Suelo, Agua, Urbano (remapeadas de ~20 clases NLCD)
- **Alineación NAIP-first**: Chips de 224×224 px con 100% de cobertura NAIP/NLCD

---

## Fuentes de Datos

Todos los datos se descargan desde [Google Earth Engine (GEE)](https://earthengine.google.com/), que provee acceso programático a petabytes de datos geoespaciales. Actualmente el pipeline usa **2 fuentes principales**:

| Fuente | Resolución | Propósito | Disponible en GEE |
|--------|------------|-----------|-------------------|
| **NAIP** | 1m | Entrada al modelo (imágenes RGBI) | `USDA/NAIP/DOQQ` |
| **NLCD** | 30m | Etiquetas de cobertura (ground truth) | `USGS/NLCD_RELEASES/2021_REL/NLCD` |

### 1. NAIP (Entrada Principal)

- **Qué es**: Imágenes NAIP (National Agriculture Imagery Program) de 1m de resolución
- **Para qué**: Imagen de entrada al modelo DINOv2. Cada chip de 224×224 px cubre **224m × 224m** de terreno real
- **Bandas**: RGBI (4 bandas: Rojo, Verde, Azul, Infrarrojo cercano)
- **Fuente**: [Google Earth Engine](https://earthengine.google.com/) — colección `USDA/NAIP/DOQQ`

### 2. NLCD (Ground Truth)

- **Qué es**: Capa NLCD Land Cover (30m) del año 2021
- **Para qué**: Proporciones de cobertura como etiquetas de supervisión débil
- **Resolución nativa**: 30m/px — cada píxel NLCD cubre un bloque de 30m × 30m
- **Fuente**: [Google Earth Engine](https://earthengine.google.com/) — colección `USGS/NLCD_RELEASES/2021_REL/NLCD`

---

## Instalación

```bash
# 1. Clonar repositorio
git clone <repo-url>
cd hack_spectral_unmixing

# 2. Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Verificar instalación
python check_integration.py
```

### Requisitos

- Python 3.9+
- 8 GB RAM (16 GB recomendado)
- 30 GB espacio en disco
- GPU opcional (acelera 10x el entrenamiento)

---

## Inicio Rápido

### Opción 1: Wizard Interactivo (Recomendado)

```bash
python setup_databases.py setup-wizard
```

### Opción 2: Paso a Paso

```bash
# 1. Verificar sistema
python check_integration.py

# 2. Descargar datos
python download_all_data.py --region california --credentials

# 3. Validar y alinear datos
python scripts/validate_and_align_data.py

# 4. Preparar dataset (extraer bags)
python scripts/prepare_dataset.py

# 5. Entrenar modelo
python scripts/train.py --epochs 50

# 6. Evaluar resultados
python scripts/evaluate.py
```

---

## Estructura del Proyecto

```
hack_spectral_unmixing/
├── data/
│   └── raw/                # Datos crudos NAIP + NLCD (5 regiones originales)
│
├── models/
│   ├── dinov2_deepset.py   # Arquitectura DINOv2 + DeepSet + HybridLoss
│   └── deepset.py          # Arquitectura DeepSet original (legacy)
│
├── scripts/
│   ├── reprocesar_embonado.py        # Preprocesamiento v4: NAIP-first 224×224
│   ├── generar_csv_database.py       # Genera database.csv con metadatos
│   ├── entrenar_v4.py                # Entrenamiento v4 (actual)
│   ├── entrenar_v3.py                # Entrenamiento v3 (referencia)
│   ├── download_sentinel2_odata.py   # Descarga Sentinel-2
│   ├── download_usgs_data.py         # Descarga NAIP/Landsat
│   └── prepare_dataset.py            # Extrae bags (legacy)
│
├── configs/
│   └── config.yaml         # Configuración del modelo
│
├── utils/
│   ├── dataset.py          # DataLoaders PyTorch
│   ├── metrics.py          # R², RMSE, MAE
│   └── visualization.py    # Gráficos
│
├── notebooks/
│   └── 01_demo_synthetic.ipynb  # Demo interactiva
│
├── setup_databases.py      # Script maestro de descarga
├── check_integration.py    # Verificador del sistema
└── requirements.txt
```

---

## Arquitectura: DINOv2 + DeepSet

El modelo combina **DINOv2 ViT-B/14** (backbone de visión preentrenado por Meta) con una arquitectura **DeepSet** invariante a permutaciones:

```
f(X) = ρ(⊕ᵢ φ(xᵢ))

Donde:
  φ (phi)  : DINOv2 ViT-B/14 (frozen) - extrae features de 768 dimensiones
  ⊕        : Mean pooling (agregación simétrica)
  ρ (rho)  : MLP (768 → 384 → 192 → 4) + Softmax
```

### Flujo de Datos (v4)

```
┌──────────────────────────────────────────────────────────────┐
│  ENTRADA: Chip NAIP 224×224 px, 4 bandas (R, G, B, NIR)     │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Channel Adapter (1×1 Conv)                                  │
│  └─ 4 canales (RGBI) → 3 canales (RGB para DINOv2)         │
│                                                              │
│  φ (DINOv2 ViT-B/14, frozen)                                │
│  └─ 224×224 → 256 patch tokens × 768-dim + CLS token        │
│                                                              │
│  ⊕ (Mean Pooling)                                           │
│  └─ 256 tokens → 1 vector de 768 dimensiones                │
│                                                              │
│  ρ (MLP + Softmax)                                           │
│  └─ 768 → 384 → 192 → 4 proporciones                       │
│                                                              │
├──────────────────────────────────────────────────────────────┤
│  SALIDA: [p_vegetación, p_suelo, p_agua, p_urbano]          │
│          (suma = 1.0)                                        │
└──────────────────────────────────────────────────────────────┘
```

### Detalles del modelo

- **DINOv2 frozen**: 86.6M parámetros congelados, solo se entrenan 371K parámetros del MLP
- **Loss híbrida**: `0.3 × KL_divergence + 0.7 × RMSE`
- **Mixed precision (AMP)**: Permite entrenar en GPUs con 4GB de VRAM (RTX 3050)

---

## Mapeo de Clases: De 20 a 4

### ¿Por qué 4 clases y no las 20 originales de NLCD?

NLCD tiene ~20 categorías de cobertura terrestre (11=Agua, 21-24=Desarrollado, 31=Suelo desnudo, 41-43=Bosques, 52=Arbustos, 71=Pastizales, 81-82=Cultivos, 90/95=Humedales). Usamos **4 clases** por tres razones:

1. **Resolución efectiva**: A 1m/px con chips de 224×224, la mayoría de los píxeles son mezclas. Distinguir 20 clases con proporciones subpixel requeriría mucha más supervisión
2. **Agrupación natural**: Las 20 clases NLCD se agrupan lógicamente en 4 macro-clases que capturan los ejes principales de variación de cobertura terrestre
3. **Estabilidad del entrenamiento**: Con supervisión débil (solo proporciones, no etiquetas por píxel), menos clases produce gradientes más estables y convergencia más rápida

### Tabla de remapeo

| Clase HACK | Índice | Códigos NLCD originales | Descripción |
|------------|--------|------------------------|-------------|
| **Vegetación** | 0 | 41, 42, 43, 52, 71, 81, 82, 90, 95 | Bosques, arbustos, cultivos, pasto, humedales |
| **Suelo** | 1 | 31 | Terreno desnudo, rocas |
| **Agua** | 2 | 11, 12 | Agua abierta, hielo/nieve |
| **Urbano** | 3 | 21, 22, 23, 24 | Desarrollado (baja, media, alta intensidad) |

Los píxeles NLCD que no caen en ninguna de estas categorías se ignoran durante el preprocesamiento.

---

## Problema de Alineación Espacial y su Solución

### El problema (v1-v3)

En las versiones anteriores existía un **desajuste espacial crítico** entre las imágenes NAIP y las etiquetas NLCD:

```
NLCD: bloques de 16×16 px @ 30m = 480m × 480m (proporciones de referencia)
NAIP: parches de 32×32 px @ 1m  =  32m × 32m  (entrada al modelo)
```

El parche NAIP cubría solo **0.4%** del área del bloque NLCD correspondiente. El modelo intentaba predecir proporciones de un área de 480m mirando solo 32m de imagen — como intentar adivinar el contenido de una habitación mirando por una cerradura.

### La solución (v4): Alineación NAIP-first

En v4 invertimos la lógica: en vez de partir del grid NLCD, **partimos del grid NAIP**:

1. **Generar chips desde NAIP**: Dividir la imagen NAIP en chips de **224×224 px** (= 224m × 224m a 1m/px)
2. **Calcular proporciones por intersección espacial**: Para cada chip NAIP, encontrar todos los píxeles NLCD que intersectan su footprint geográfico y calcular proporciones **ponderadas por área** de intersección
3. **Entrada nativa a DINOv2**: 224×224 px es casi exactamente el tamaño que espera DINOv2 (224×224), eliminando el upscaling artificial de 7x que se hacía antes

```
Antes (v3):  NAIP 32×32 → upscale 7x → DINOv2 224×224  (0.4% cobertura)
Ahora (v4):  NAIP 224×224 → resize 1.0x → DINOv2 224×224 (100% cobertura)
```

### Resultado

| Métrica | v3 (32×32, 0.4%) | v4 (224×224, 100%) |
|---------|-------------------|---------------------|
| Cobertura NAIP/NLCD | 0.4% | **100%** |
| Upscale a DINOv2 | 7x artificial | **~1x nativo** |
| Val R² | 0.7983 | **0.9283+** |
| Regiones | 16 | 12 (con más datos por región) |
| Chips totales | 108K | **397K** |

---

## Configuración (v4)

La configuración del entrenamiento está en `scripts/entrenar_v4.py`:

```python
CONFIG = {
    # Modelo
    'dinov2_model': 'dinov2_vitb14',    # Backbone DINOv2 ViT-B/14
    'freeze_backbone': True,             # Solo entrena el MLP head
    'input_channels': 4,                 # NAIP: R, G, B, NIR
    'feature_dim': 768,                  # Dimensión de features DINOv2
    'hidden_dims': [384, 192],           # Capas ocultas del MLP
    'num_classes': 4,                    # Vegetación, Suelo, Agua, Urbano
    'aggregation': 'mean',               # Mean pooling

    # Entrenamiento (RTX 3050 4GB)
    'batch_size': 16,
    'epochs': 50,
    'lr': 5e-4,
    'use_amp': True,                     # Mixed precision
    'loss_alpha': 0.3,                   # 0.3*KL + 0.7*RMSE

    # Early stopping
    'patience': 10,
    'lr_patience': 5,
    'lr_factor': 0.5,
}
```

---

## Descarga de Datos

### Credenciales Necesarias

| Servicio | Registro | Variables de Entorno |
|----------|----------|---------------------|
| **Copernicus** | [dataspace.copernicus.eu](https://dataspace.copernicus.eu/) | `COPERNICUS_USERNAME`, `COPERNICUS_PASSWORD` |
| **USGS** | [ers.cr.usgs.gov/register](https://ers.cr.usgs.gov/register) | `USGS_USERNAME`, `USGS_PASSWORD` |

### Comandos de Descarga

```bash
# Descargar todo automáticamente
python download_all_data.py \
    --region california \
    --copernicus-user tu_email \
    --copernicus-pass tu_password \
    --usgs-user tu_usuario \
    --usgs-pass tu_password

# O por separado:

# 1. NLCD (automático, sin credenciales)
python setup_databases.py nlcd

# 2. Sentinel-2
python scripts/download_sentinel2_odata.py \
    --region california \
    --cloud-cover 20 \
    --max-results 5

# 3. NAIP
python scripts/download_usgs_data.py \
    --dataset NAIP \
    --region california \
    --year 2022

# 4. Landsat (opcional)
python scripts/download_usgs_data.py \
    --dataset LANDSAT_8 \
    --region california
```

---

## Pipeline Completo

### Fase 1: Preparación de Datos

```bash
# Verificar sistema
python check_integration.py

# Descargar datos
python download_all_data.py --region california

# Validar alineamiento espacial
python scripts/validate_and_align_data.py

# Extraer bags
python scripts/prepare_dataset.py \
    --patch-size 32 \
    --min-entropy 0.3 \
    --output data/processed/
```

### Fase 2: Entrenamiento

```bash
python scripts/train.py \
    --config configs/config.yaml \
    --epochs 50 \
    --batch-size 32 \
    --checkpoint-dir checkpoints/
```

**Monitor durante entrenamiento:**
- Training loss → debe decrecer
- Validation R² → debe aumentar (objetivo: > 0.85)

### Fase 3: Evaluación

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --data data/processed/bags_test.npz
```

**Métricas calculadas:**
- R² Score (coeficiente de determinación)
- RMSE (error cuadrático medio)
- MAE (error absoluto medio)
- Per-class R² (por cada clase)

### Fase 4: Inferencia

```bash
# Sobre imagen completa
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image data/raw/naip/scene_01.tif \
    --output results/classification_map.tif
```

---

## Uso del Modelo Entrenado

### Cargar el Mejor Checkpoint

```python
import torch
import numpy as np
from models.dinov2_deepset import create_dinov2_deepset

# Configuración
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "checkpoints/dinov2_best.pt"

# Cargar modelo (4 canales para NAIP, 6 para Sentinel-2)
model = create_dinov2_deepset(
    mode="frozen",
    input_channels=4,    # NAIP: 4 (RGBI), Sentinel-2: 6
    num_classes=4        # Vegetación, Suelo, Agua, Urbano
)

# Cargar pesos
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(DEVICE)
model.eval()

print(f"Modelo cargado - Época: {checkpoint.get('epoch', 'N/A')}")
print(f"Mejor R²: {checkpoint.get('best_val_r2', 'N/A'):.4f}")
```

### Formato de Entrada

El modelo espera **chips de 224×224 píxeles** con la siguiente estructura:

```python
# Entrada: Tensor de shape (batch_size, num_instances, channels, height, width)
# Para NAIP:  (B, N, 4, 224, 224) - 4 canales: R, G, B, NIR

# Valores normalizados entre 0 y 1 (los datos .npy están en uint8 0-255)
patches = torch.FloatTensor(batch_size, num_instances, 4, 224, 224)
patches = patches / 255.0

# Máscara indicando patches válidos (1=válido, 0=padding)
mask = torch.ones(batch_size, num_instances)
```

### Inferencia Básica

```python
import torch
import numpy as np

def predict_proportions(model, patches, device):
    """
    Predice proporciones de cobertura para un batch de patches.

    Args:
        model: Modelo DINOv2-DeepSet cargado
        patches: numpy array de shape (N, channels, 224, 224) o (channels, 224, 224)
        device: torch.device

    Returns:
        numpy array con proporciones [vegetación, suelo, agua, urbano]
    """
    model.eval()

    # Asegurar formato correcto
    if patches.ndim == 3:
        patches = patches[np.newaxis, ...]  # Agregar dimensión de batch

    # Convertir a tensor: (batch, 1, channels, H, W)
    patches_tensor = torch.FloatTensor(patches).unsqueeze(1).to(device)

    # Máscara (todos válidos)
    mask = torch.ones(patches_tensor.shape[0], 1).to(device)

    # Normalizar si es necesario
    if patches_tensor.max() > 1.0:
        patches_tensor = patches_tensor / 255.0

    # Inferencia
    with torch.no_grad():
        proportions = model(patches_tensor, mask)

    return proportions.cpu().numpy()

# Ejemplo de uso
patch = np.random.rand(4, 224, 224).astype(np.float32)  # NAIP chip simulado
result = predict_proportions(model, patch, DEVICE)
print(f"Proporciones: Veg={result[0,0]:.2f}, Suelo={result[0,1]:.2f}, "
      f"Agua={result[0,2]:.2f}, Urbano={result[0,3]:.2f}")
```

### Inferencia sobre Imagen GeoTIFF

```python
import rasterio
from rasterio.windows import Window
import numpy as np

def predict_image(model, image_path, patch_size=224, device='cuda'):
    """
    Genera mapa de proporciones para una imagen GeoTIFF completa.

    Args:
        model: Modelo cargado
        image_path: Ruta al archivo GeoTIFF (NAIP)
        patch_size: Tamaño de chip (default: 224)
        device: Dispositivo de cómputo

    Returns:
        numpy array de shape (H//patch_size, W//patch_size, 4) con proporciones
    """
    model.eval()

    with rasterio.open(image_path) as src:
        height, width = src.height, src.width
        n_rows = height // patch_size
        n_cols = width // patch_size

        # Array de resultados
        proportions_map = np.zeros((n_rows, n_cols, 4), dtype=np.float32)

        for i in range(n_rows):
            for j in range(n_cols):
                # Extraer patch
                window = Window(j * patch_size, i * patch_size, patch_size, patch_size)
                patch = src.read(window=window)  # (channels, H, W)

                # Normalizar
                patch = patch.astype(np.float32)
                if patch.max() > 1.0:
                    patch = patch / 255.0

                # Predecir
                patch_tensor = torch.FloatTensor(patch).unsqueeze(0).unsqueeze(0).to(device)
                mask = torch.ones(1, 1).to(device)

                with torch.no_grad():
                    pred = model(patch_tensor, mask)

                proportions_map[i, j] = pred.cpu().numpy()[0]

        return proportions_map, src.crs, src.transform

# Uso
proportions, crs, transform = predict_image(model, "data/raw/naip/imagen.tif", device=DEVICE)
print(f"Mapa generado: {proportions.shape}")  # (filas, columnas, 4 clases)
```

### Visualización de Resultados

```python
import matplotlib.pyplot as plt

def visualize_proportions(proportions_map, save_path=None):
    """Visualiza mapa de proporciones como imagen RGB compuesta."""

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
    cmaps = ['Greens', 'Oranges', 'Blues', 'Grays']

    for i, (name, cmap) in enumerate(zip(class_names, cmaps)):
        im = axes[i].imshow(proportions_map[:, :, i], cmap=cmap, vmin=0, vmax=1)
        axes[i].set_title(name)
        axes[i].axis('off')
        plt.colorbar(im, ax=axes[i], fraction=0.046)

    # Composición RGB: Vegetación(G), Agua(B), Urbano(R)
    rgb = np.stack([
        proportions_map[:, :, 3],  # Urbano -> R
        proportions_map[:, :, 0],  # Vegetación -> G
        proportions_map[:, :, 2],  # Agua -> B
    ], axis=-1)
    axes[4].imshow(rgb)
    axes[4].set_title('Composición RGB')
    axes[4].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

# Uso
visualize_proportions(proportions, save_path="results/mapa_proporciones.png")
```

### Información del Checkpoint

El checkpoint guardado contiene:

```python
checkpoint = {
    'epoch': int,                    # Época del mejor modelo
    'model_state_dict': dict,        # Pesos del modelo
    'optimizer_state_dict': dict,    # Estado del optimizador
    'best_val_r2': float,           # Mejor R² en validación
    'train_losses': list,           # Historial de loss de entrenamiento
    'val_losses': list,             # Historial de loss de validación
    'val_r2s': list,                # Historial de R² de validación
}

# Inspeccionar checkpoint
checkpoint = torch.load("checkpoints/dinov2_best.pt", weights_only=False)
print(f"Época: {checkpoint['epoch']}")
print(f"Mejor R²: {checkpoint['best_val_r2']:.4f}")
print(f"Keys disponibles: {checkpoint.keys()}")
```

### Datos de entrenamiento

Los datos v4 están en `E:\Nuvopreprocesamiento_de_embonamiento\`:

| Archivo | Shape | Descripción |
|---------|-------|-------------|
| `train_patches.npy` | (294,674, 4, 224, 224) uint8 | Chips NAIP de entrenamiento |
| `train_proportions.npy` | (294,674, 4) float32 | Proporciones NLCD |
| `val_patches.npy` | (52,001, 4, 224, 224) uint8 | Chips de validación |
| `val_proportions.npy` | (52,001, 4) float32 | Proporciones de validación |
| `test_patches.npy` | (51,094, 4, 224, 224) uint8 | Test (New Orleans, independiente) |
| `test_proportions.npy` | (51,094, 4) float32 | Proporciones de test |

Cada chip cubre **224m × 224m** de terreno real a 1m/px.

---

## Resultados

### Progreso histórico

| Versión | Datos | Val R² | Val RMSE | Notas |
|---------|-------|--------|----------|-------|
| v3 | 108K chips 32×32 (16 regiones) | 0.7983 | ~0.15 | DINOv2 frozen, 0.4% cobertura |
| **v4** | **397K chips 224×224 (12 regiones)** | **0.9283+** | **0.0965** | **NAIP-first, 100% cobertura** |

### v4 — Entrenamiento en curso

| Época | Train Loss | Val Loss | Val R² | Val RMSE |
|-------|-----------|----------|--------|----------|
| 1 | 0.1170 | 0.1015 | 0.9107 | 0.1077 |
| 2 | 0.1041 | 0.0970 | 0.9154 | 0.1048 |
| 3 | 0.1002 | 0.0924 | 0.9213 | 0.1011 |
| 4 | 0.0975 | 0.0908 | 0.9234 | 0.0997 |
| 5 | 0.0955 | 0.0895 | 0.9251 | 0.0986 |
| 6 | 0.0941 | 0.0896 | 0.9252 | 0.0986 |
| 7 | 0.0929 | 0.0878 | 0.9272 | 0.0972 |
| 8 | 0.0919 | 0.0871 | **0.9283** | **0.0965** |

El gap train-val se reduce con cada época (0.0155 → 0.0048), sin signos de overfitting.

---

## Regiones Predefinidas

| Región | Coordenadas (bbox) | Características |
|--------|-------------------|-----------------|
| `california` | 32.5, -124.5, 42.0, -114.0 | Agrícola + Urbano |
| `texas` | 25.8, -106.6, 36.5, -93.5 | Urbano + Semiárido |
| `florida` | 24.5, -87.6, 30.8, -80.0 | Urbano + Agua |
| `colorado` | 37.0, -109.0, 41.0, -102.0 | Montañoso |

---

## Solución de Problemas

| Problema | Solución |
|----------|----------|
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| Error de credenciales | Verificar variables de entorno |
| Datos no alineados | `python scripts/validate_and_align_data.py` |
| GPU no detectada | Verificar CUDA: `python -c "import torch; print(torch.cuda.is_available())"` |
| Out of memory | Reducir `batch_size` en config.yaml |

---

## Tests

```bash
# Ejecutar todos los tests
pytest tests/ -v

# Con cobertura
pytest tests/ -v --cov=models --cov=utils

# Test específico de invariancia
pytest tests/test_model.py::test_permutation_invariance -v
```
## Autoría

### Autores principales
- Leonardo Jiménez Martínez (metamatematico) — mantenedor principal  
  Correos: leonsinmiedo@gmail.com, leonardoj@ciencias.unam.mx
- Mario Mercado Sánchez  (ometitlan)
  Correo: ometitlan@gmail.com


---

## Referencias

- **DINOv2**: Oquab et al. (2023) - "DINOv2: Learning Robust Visual Features without Supervision" ([arXiv:2304.07193](https://arxiv.org/abs/2304.07193))
- **DeepSet**: Zaheer et al. (2017) - "Deep Sets" ([arXiv:1703.06114](https://arxiv.org/abs/1703.06114))
- **NLCD**: [USGS National Land Cover Database](https://www.usgs.gov/centers/eros/science/national-land-cover-database)
- **NAIP**: [USDA NAIP Imagery](https://naip-usdaonline.hub.arcgis.com/)
- **Google Earth Engine**: [earthengine.google.com](https://earthengine.google.com/)

---

## Licencia

MIT License

---

## Contribuir

1. Fork el repositorio
2. Crear rama feature (`git checkout -b feature/nueva-funcionalidad`)
3. Commit cambios (`git commit -am 'Agregar nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Crear Pull Request
