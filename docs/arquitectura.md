# Arquitectura del Modelo HACK

## Visión General

HACK (Hardware Affordable Cost-effective Knowledge) implementa una arquitectura **DeepSet** para unmixing espectral débilmente supervisado. El modelo predice proporciones de cobertura terrestre a partir de conjuntos de patches satelitales.

```
                    ARQUITECTURA DEEPSET

     ┌─────────────────────────────────────────────────┐
     │                                                 │
     │   f(X) = ρ(⊕ᵢ φ(xᵢ))                           │
     │                                                 │
     │   Donde:                                        │
     │     φ : Extractor de características (CNN)     │
     │     ⊕ : Agregación simétrica (mean pooling)    │
     │     ρ : Procesador global (MLP + softmax)      │
     │                                                 │
     └─────────────────────────────────────────────────┘
```

---

## Componentes del Modelo

### 1. Feature Extractor (φ)

**Archivo**: `models/deepset.py` - Clase `FeatureExtractor`

Extrae un vector de características de cada patch individual.

```python
# Configuración por defecto
FeatureExtractor(
    backbone="resnet18",      # Backbone CNN
    pretrained=True,          # Usar pesos ImageNet
    freeze=False,             # Entrenar backbone
    input_channels=4,         # NAIP: RGBI
    feature_dim=512           # Dimensión de salida
)
```

**Backbones soportados**:

| Backbone | Dimensión salida | Parámetros | Uso recomendado |
|----------|------------------|------------|-----------------|
| `resnet18` | 512 | 11M | Rápido, baseline |
| `resnet34` | 512 | 21M | Balance velocidad/precisión |
| `resnet50` | 2048 | 25M | Mayor capacidad |
| `dinov2_small` | 384 | 22M | Features autosupervisados |
| `dinov2_base` | 768 | 86M | Mejor generalización |

**Adaptación multicanal**:

Para imágenes con más de 3 canales (NAIP tiene 4: RGBI), el modelo adapta automáticamente la primera capa convolucional:

```python
# Canales extra se inicializan como promedio de RGB
if input_channels > 3:
    new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True)
```

**Entrada/Salida**:
- **Entrada**: `(batch, num_instances, channels, height, width)` o `(batch, channels, height, width)`
- **Salida**: `(batch, num_instances, feature_dim)` o `(batch, feature_dim)`

---

### 2. Aggregator (⊕)

**Archivo**: `models/deepset.py` - Clase `Aggregator`

Combina las características de todas las instancias de manera simétrica (invariante a permutaciones).

```python
Aggregator(
    method="mean",        # Método de agregación
    feature_dim=512       # Dimensión de entrada
)
```

**Métodos de agregación**:

| Método | Fórmula | Características |
|--------|---------|-----------------|
| `mean` | `(1/n) Σᵢ vᵢ` | Robusto, normalizado por tamaño |
| `sum` | `Σᵢ vᵢ` | Sensible al tamaño del bag |
| `max` | `maxᵢ vᵢ` | Captura características dominantes |
| `attention` | `Σᵢ αᵢvᵢ` | Pesos aprendidos por instancia |

**Attention Pooling** (cuando `method="attention"`):

```python
# Arquitectura del módulo de atención
attention = nn.Sequential(
    nn.Linear(feature_dim, 128),
    nn.Tanh(),
    nn.Linear(128, 1)
)
# Los pesos se normalizan con softmax
weights = softmax(attention(features))
aggregated = sum(weights * features)
```

**Manejo de máscaras**:

Para bags con padding (número variable de patches), se usa una máscara booleana:

```python
# mask: True = patch válido, False = padding
aggregated = features.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
```

**Entrada/Salida**:
- **Entrada**: `(batch, num_instances, feature_dim)`, `mask: (batch, num_instances)`
- **Salida**: `(batch, feature_dim)`

---

### 3. Global Processor (ρ)

**Archivo**: `models/deepset.py` - Clase `GlobalProcessor`

Transforma el vector agregado en una distribución de probabilidades sobre las clases.

```python
GlobalProcessor(
    feature_dim=512,          # Dimensión de entrada
    hidden_dims=[256, 128],   # Capas ocultas
    num_classes=4,            # Clases de salida
    dropout=0.3               # Regularización
)
```

**Arquitectura MLP**:

```
Input (512)
    │
    ├── Linear(512, 256)
    ├── BatchNorm1d(256)
    ├── ReLU
    ├── Dropout(0.3)
    │
    ├── Linear(256, 128)
    ├── BatchNorm1d(128)
    ├── ReLU
    ├── Dropout(0.3)
    │
    └── Linear(128, 4)
         │
      Softmax
         │
    Output: [p_veg, p_suelo, p_agua, p_urbano]
```

**Entrada/Salida**:
- **Entrada**: `(batch, feature_dim)`
- **Salida**: `(batch, num_classes)` - probabilidades que suman 1

---

## Modelo Completo: DeepSetModel

**Archivo**: `models/deepset.py` - Clase `DeepSetModel`

```python
from models.deepset import DeepSetModel

model = DeepSetModel(
    backbone="resnet18",
    pretrained=True,
    freeze_backbone=False,
    input_channels=4,         # NAIP: 4, Sentinel-2: 6
    feature_dim=512,
    hidden_dims=[256, 128],
    num_classes=4,
    aggregation="mean",
    dropout=0.3
)
```

### Flujo de datos completo

```
ENTRADA: Bag de N patches
┌─────────────────────────────────────────────────────────────┐
│  patches: (batch=32, instances=16, channels=4, H=32, W=32)  │
│  mask: (batch=32, instances=16) - indica patches válidos    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │   φ (Encoder)   │
                    │    ResNet18     │
                    └─────────────────┘
                              │
                    features: (32, 16, 512)
                              │
                              ▼
                    ┌─────────────────┐
                    │  ⊕ (Aggregator) │
                    │   Mean Pool     │
                    └─────────────────┘
                              │
                    aggregated: (32, 512)
                              │
                              ▼
                    ┌─────────────────┐
                    │   ρ (Decoder)   │
                    │   MLP + Softmax │
                    └─────────────────┘
                              │
                              ▼
SALIDA: Proporciones de cobertura
┌─────────────────────────────────────────────────────────────┐
│  proportions: (batch=32, classes=4)                         │
│  [vegetación, suelo, agua, urbano] - suman 1.0              │
└─────────────────────────────────────────────────────────────┘
```

---

## Funciones de Pérdida

### HybridLoss (Recomendada)

Combina KL-Divergence y RMSE:

```python
Loss = α × KL(pred || target) + (1-α) × RMSE(pred, target)
```

```python
from models.deepset import HybridLoss

loss_fn = HybridLoss(alpha=0.3)  # 30% KL, 70% RMSE
loss = loss_fn(predictions, targets)
```

**¿Por qué híbrida?**

| Componente | Ventaja |
|------------|---------|
| KL (30%) | Sensible a clases minoritarias (agua, suelo) |
| RMSE (70%) | Gradientes estables, penaliza errores grandes |

### ProportionLoss (Wrapper)

```python
from models.deepset import ProportionLoss

# Opciones: "hybrid", "kl", "mse", "rmse"
loss_fn = ProportionLoss(loss_type="hybrid", alpha=0.3)
```

---

## Propiedad Clave: Invariancia a Permutaciones

El modelo produce el **mismo resultado** independientemente del orden de los patches:

```python
import torch

# Crear datos de prueba
patches = torch.randn(1, 5, 4, 32, 32)  # 5 patches

# Predecir con orden original
pred1 = model(patches)

# Permutar patches
perm = torch.randperm(5)
patches_permuted = patches[:, perm, :, :, :]

# Predecir con orden permutado
pred2 = model(patches_permuted)

# Las predicciones son idénticas
assert torch.allclose(pred1, pred2, atol=1e-6)
```

Esta propiedad emerge de:
1. **φ** se aplica independientemente a cada patch
2. **⊕** es una operación simétrica (mean, sum, max)
3. **ρ** opera sobre el vector agregado

---

## Modos de Inferencia

### 1. Inferencia sobre Bag (modo principal)

```python
# Entrada: bag de patches
patches = torch.randn(1, 16, 4, 32, 32)
mask = torch.ones(1, 16)

proportions = model(patches, mask)
# proportions: [0.45, 0.15, 0.10, 0.30] = [veg, suelo, agua, urbano]
```

### 2. Inferencia por Instancia

```python
# Entrada: patch individual
patch = torch.randn(1, 4, 32, 32)

proportions = model.predict_instance(patch)
# Útil para generar mapas de clasificación
```

### 3. Con logits por instancia (para análisis)

```python
proportions, instance_logits = model(patches, mask, return_instance_logits=True)
# instance_logits: (batch, num_instances, num_classes)
```

---

## Configuración Recomendada

### Para NAIP (4 canales, 1m resolución)

```python
model = DeepSetModel(
    backbone="resnet18",
    input_channels=4,
    feature_dim=512,
    aggregation="mean",
    num_classes=4
)
```

### Para Sentinel-2 (6 canales, 10m resolución)

```python
model = DeepSetModel(
    backbone="resnet34",
    input_channels=6,
    feature_dim=512,
    aggregation="attention",  # Mejor para multi-escala
    num_classes=4
)
```

### Para máxima precisión (DINOv2)

```python
model = DeepSetModel(
    backbone="dinov2_base",
    input_channels=4,
    feature_dim=768,
    aggregation="mean",
    num_classes=4
)
```

---

## Diagrama de Clases

```
┌─────────────────────────────────────────────────────────────┐
│                      DeepSetModel                           │
├─────────────────────────────────────────────────────────────┤
│ + phi: FeatureExtractor                                     │
│ + aggregator: Aggregator                                    │
│ + rho: GlobalProcessor                                      │
├─────────────────────────────────────────────────────────────┤
│ + forward(x, mask) → proportions                            │
│ + predict_instance(x) → proportions                         │
└─────────────────────────────────────────────────────────────┘
           │              │              │
           ▼              ▼              ▼
┌─────────────────┐ ┌───────────┐ ┌─────────────────┐
│FeatureExtractor │ │ Aggregator│ │ GlobalProcessor │
├─────────────────┤ ├───────────┤ ├─────────────────┤
│ backbone: CNN   │ │ method    │ │ mlp: Sequential │
│ projection      │ │ attention │ │ num_classes     │
├─────────────────┤ ├───────────┤ ├─────────────────┤
│ forward(x)      │ │ forward() │ │ forward(x)      │
└─────────────────┘ └───────────┘ └─────────────────┘
```

---

## Referencias

- **DeepSets**: Zaheer et al. (2017) - [arXiv:1703.06114](https://arxiv.org/abs/1703.06114)
- **ResNet**: He et al. (2016) - [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- **DINOv2**: Oquab et al. (2023) - [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
