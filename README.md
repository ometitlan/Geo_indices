# HACK Spectral Unmixing

Sistema de **Unmixing Espectral Débilmente Supervisado** para clasificación de coberturas terrestres en USA usando arquitectura **DeepSet**.

## Descripci贸n

**HACK** (Hardware Affordable Cost-effective Knowledge) entrena un modelo que aprende a clasificar coberturas de suelo usando **solo proporciones agregadas** (sin etiquetas a nivel de píxel), lo cual es significativamente más económico que la supervisión tradicional.

### Características Principales

- **Supervisión débil**: Solo requiere proporciones de clases, no etiquetas pixel-level
- **Arquitectura DeepSet**: Invariante a permutaciones, procesa bags de tamaño variable
- **Multi-sensor**: Integra datos de Sentinel-2, NAIP, NLCD y opcionalmente Landsat
- **4 clases de cobertura**: Vegetación, Suelo, Agua, Urbano

---

## Fuentes de Datos

El sistema utiliza **4 fuentes de datos** complementarias para clasificación y validación de coberturas en USA:

| Fuente | Resolución | Propósito | Proveedor |
|--------|------------|-----------|-----------|
| **Sentinel-2** | 10m | Entrada principal multiespectral | Copernicus |
| **NAIP** | 1m | Referencia visual alta resolución | USGS |
| **NLCD** | 30m | Etiquetas categóricas (ground truth) | MRLC |
| **Landsat** | 30m | Opcional - análisis multitemporal | USGS |

### 1. Sentinel-2 (Entrada Principal)

- **Qué es**: Productos Sentinel-2 Level-2A (Surface Reflectance, 10-20m)
- **Para qué**: Imagen base multiespectral para el modelo (features de entrada)
- **Bandas utilizadas**: B02 (Azul), B03 (Verde), B04 (Rojo), B08 (NIR)
- **Fuente**: [Copernicus Data Space](https://dataspace.copernicus.eu/)

### 2. NAIP (Referencia de Alta Resolución)

- **Qué es**: Imágenes NAIP (National Agriculture Imagery Program) de 1m
- **Para qué**: Verdad visual de alta resolución para fotointerpretación
- **Bandas**: RGBI (4 bandas: Rojo, Verde, Azul, Infrarrojo cercano)
- **Fuente**: [USGS EarthExplorer](https://earthexplorer.usgs.gov/)

### 3. NLCD (Etiquetas para Validación)

- **Qué es**: Capa NLCD Land Cover (30m) del año 2021
- **Para qué**: Etiquetas categóricas para evaluación cuantitativa (ground truth)
- **Clases**: 16 clases NLCD mapeadas a 4 clases HACK
- **Fuente**: [MRLC](https://www.mrlc.gov/data)

### 4. Landsat (Opcional)

- **Qué es**: Escenas Landsat 8/9 Level-2 (Surface Reflectance, 30m)
- **Para qué**: Serie temporal larga para análisis multitemporal
- **Fuente**: [USGS EarthExplorer](https://earthexplorer.usgs.gov/)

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
│   ├── raw/
│   │   ├── sentinel2/      # Imágenes Sentinel-2 L2A
│   │   ├── naip/           # Imágenes NAIP (1m)
│   │   ├── nlcd/           # NLCD Land Cover (30m)
│   │   └── landsat/        # Landsat 8/9 (opcional)
│   └── processed/          # Bags procesados (.npz)
│
├── models/
│   └── deepset.py          # Arquitectura DeepSet
│
├── scripts/
│   ├── download_sentinel2_odata.py   # Descarga Sentinel-2
│   ├── download_usgs_data.py         # Descarga NAIP/Landsat
│   ├── prepare_dataset.py            # Extrae bags
│   ├── train.py                      # Entrenamiento
│   ├── evaluate.py                   # Evaluación
│   └── inference.py                  # Predicción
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
├── download_all_data.py    # Descarga unificada (4 fuentes)
├── check_integration.py    # Verificador del sistema
└── requirements.txt
```

---

## Arquitectura DeepSet

El modelo DeepSet es **invariante a permutaciones**, ideal para procesar conjuntos de patches:

```
f(X) = ρ(⊕ᵢ φ(xᵢ))

Donde:
  φ (phi)  : Feature Extractor (ResNet18) - extrae features de cada patch
  ⊕        : Agregación simétrica (mean/sum/max/attention)
  ρ (rho)  : Global Processor (MLP) - predice proporciones
```

### Flujo de Datos

```
┌─────────────────────────────────────────────────────────────┐
│  ENTRADA: Bag de N patches NAIP (32×32, 4 bandas RGBI)     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  φ (Feature Extraction)                                     │
│  ├─ Patch 1 → ResNet18 → 512-dim vector                    │
│  ├─ Patch 2 → ResNet18 → 512-dim vector                    │
│  └─ Patch N → ResNet18 → 512-dim vector                    │
│                                                             │
│  ⊕ (Agregación)                                            │
│  └─ Mean pooling → 512-dim aggregated vector               │
│                                                             │
│  ρ (Global Processor)                                       │
│  └─ MLP → [p_veg, p_suelo, p_agua, p_urbano]              │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  SALIDA: Proporciones predichas (suma = 1.0)               │
└─────────────────────────────────────────────────────────────┘
```

---

## Mapeo de Clases

| Clase HACK | Índice | Códigos NLCD | Descripción |
|------------|--------|--------------|-------------|
| **Vegetación** | 0 | 41-43, 52, 71, 81-82 | Bosques, arbustos, cultivos, pasto |
| **Suelo** | 1 | 31 | Terreno desnudo, rocas |
| **Agua** | 2 | 11 | Agua abierta, ríos, lagos |
| **Urbano** | 3 | 21-24 | Estructuras, carreteras, áreas desarrolladas |

---

## Configuración

El archivo `configs/config.yaml` controla todos los parámetros:

```yaml
# Modelo
model:
  backbone: "resnet18"      # resnet18, resnet34, resnet50, dinov2
  pretrained: true
  aggregation: "mean"       # mean, sum, max, attention
  feature_dim: 512

# Entrenamiento
training:
  epochs: 100
  batch_size: 32
  lr: 0.001
  loss:
    type: "hybrid"          # hybrid = α*KL + (1-α)*RMSE
    alpha: 0.3

# Datos
data:
  sentinel2:
    resolution: 10
    bands: ["B02", "B03", "B04", "B08"]
  naip:
    resolution: 1
    bands: 4
  nlcd:
    resolution: 30
    year: 2021
  landsat:                  # Opcional
    resolution: 30
    bands: ["B2", "B3", "B4", "B5"]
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

El modelo espera **patches de 32×32 píxeles** con la siguiente estructura:

```python
# Entrada: Tensor de shape (batch_size, num_instances, channels, height, width)
# Para NAIP:  (B, N, 4, 32, 32) - 4 canales: R, G, B, NIR
# Para Sentinel-2: (B, N, 6, 32, 32) - 6 canales: B02, B03, B04, B08, B11, B12

# Valores normalizados entre 0 y 1
patches = torch.FloatTensor(batch_size, num_instances, 4, 32, 32)
patches = patches / 255.0  # Si los valores están en rango [0, 255]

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
        patches: numpy array de shape (N, channels, 32, 32) o (channels, 32, 32)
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
patch = np.random.rand(4, 32, 32).astype(np.float32)  # NAIP patch simulado
result = predict_proportions(model, patch, DEVICE)
print(f"Proporciones: Veg={result[0,0]:.2f}, Suelo={result[0,1]:.2f}, "
      f"Agua={result[0,2]:.2f}, Urbano={result[0,3]:.2f}")
```

### Inferencia sobre Imagen GeoTIFF

```python
import rasterio
from rasterio.windows import Window
import numpy as np

def predict_image(model, image_path, patch_size=32, device='cuda'):
    """
    Genera mapa de proporciones para una imagen GeoTIFF completa.

    Args:
        model: Modelo cargado
        image_path: Ruta al archivo GeoTIFF (NAIP o Sentinel-2)
        patch_size: Tamaño de patch (default: 32)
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

### Escalas Multi-Escala

Si el modelo fue entrenado con datos multi-escala (NAIP), los patches representan:

| Escala | Factor | Área Cubierta | Resolución Efectiva |
|--------|--------|---------------|---------------------|
| `fine` | 1x | 32m × 32m | 1m/px |
| `medium` | 2x | 64m × 64m | 2m/px |
| `coarse` | 4x | 128m × 128m | 4m/px |

Todos los patches tienen tamaño 32×32 píxeles, pero cubren diferentes áreas geográficas.

---

## Resultados Esperados

### Métricas de Entrenamiento

| Métrica | Objetivo | Excelente |
|---------|----------|-----------|
| Val R² | > 0.80 | > 0.90 |
| Val RMSE | < 0.15 | < 0.10 |
| Test R² | > 0.78 | > 0.88 |

### Performance por Clase

```
Vegetación: R² = 0.88, RMSE = 0.10
Suelo:      R² = 0.84, RMSE = 0.12
Agua:       R² = 0.90, RMSE = 0.08
Urbano:     R² = 0.82, RMSE = 0.14
```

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

- **DeepSet**: Zaheer et al. (2017) - "Deep Sets" ([arXiv:1703.06114](https://arxiv.org/abs/1703.06114))
- **NLCD**: [USGS National Land Cover Database](https://www.usgs.gov/centers/eros/science/national-land-cover-database)
- **Sentinel-2**: [ESA Sentinel-2 Mission](https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-2)
- **NAIP**: [USDA NAIP Imagery](https://naip-usdaonline.hub.arcgis.com/)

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
