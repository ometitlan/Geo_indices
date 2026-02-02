# Documentación HACK

Bienvenido a la documentación del sistema **HACK** (Hardware Affordable Cost-effective Knowledge) para unmixing espectral débilmente supervisado.

---

## Índice

### Guías

| Documento | Descripción |
|-----------|-------------|
| [Guía Rápida](guia_rapida.md) | Empezar en 30 minutos |
| [Arquitectura](arquitectura.md) | Diseño técnico del modelo |

### Ejemplos

| Ejemplo | Descripción |
|---------|-------------|
| [01_entrenamiento_basico.py](../examples/01_entrenamiento_basico.py) | Entrenar desde cero |
| [02_inferencia_imagen.py](../examples/02_inferencia_imagen.py) | Predecir sobre imágenes |
| [03_visualizacion.py](../examples/03_visualizacion.py) | Visualizar resultados |

---

## Visión General

HACK es un sistema que aprende a clasificar coberturas terrestres usando **supervisión débil**: solo necesita proporciones agregadas, no etiquetas pixel a pixel.

### Problema que Resuelve

```
SUPERVISIÓN TRADICIONAL              HACK (Supervisión Débil)
─────────────────────────            ────────────────────────
Cada píxel etiquetado                Solo proporciones por región
Costo: $$$$ (anotación manual)       Costo: $ (derivado de NLCD)
Miles de horas de trabajo            Automático
```

### Arquitectura

```
f(X) = ρ(⊕ᵢ φ(xᵢ))

Entrada: Bag de patches satelitales {x₁, x₂, ..., xₙ}
   │
   ├─ φ: Extrae features de cada patch (ResNet18)
   │
   ├─ ⊕: Agrega features simétricamente (mean pooling)
   │
   └─ ρ: Produce proporciones (MLP + softmax)

Salida: [vegetación, suelo, agua, urbano] ∈ Δ³
```

### Clases de Cobertura

| Clase | Color | Descripción |
|-------|-------|-------------|
| **Vegetación** | 🟢 | Bosques, cultivos, pasto |
| **Suelo** | 🟤 | Terreno desnudo, rocas |
| **Agua** | 🔵 | Ríos, lagos, océano |
| **Urbano** | ⬛ | Edificios, carreteras |

---

## Flujo de Trabajo

```
1. DATOS          2. PREPARAR       3. ENTRENAR       4. USAR
────────────      ─────────────     ────────────      ─────────
Sentinel-2   ──┐
NAIP         ──┼──► Extraer    ──►  DeepSet     ──►  Predicción
NLCD         ──┘    bags            Training         Mapas
```

### Comandos Principales

```bash
# Verificar instalación
python check_integration.py

# Descargar datos de ejemplo
python scripts/download_sample_data.py

# Preparar dataset
python scripts/prepare_dataset.py

# Entrenar
python scripts/train.py --epochs 50

# Evaluar
python scripts/evaluate.py

# Predecir
python scripts/inference.py --image mi_imagen.tif
```

---

## Métricas de Éxito

| Métrica | Aceptable | Bueno | Excelente |
|---------|-----------|-------|-----------|
| R² | > 0.75 | > 0.85 | > 0.90 |
| RMSE | < 0.20 | < 0.12 | < 0.08 |

---

## Recursos Adicionales

- **Paper DeepSets**: [arXiv:1703.06114](https://arxiv.org/abs/1703.06114)
- **NLCD**: [usgs.gov/nlcd](https://www.usgs.gov/centers/eros/science/national-land-cover-database)
- **Sentinel-2**: [sentinels.copernicus.eu](https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-2)

---

## Estructura del Proyecto

```
hack_spectral_unmixing/
├── docs/                    # ← Estás aquí
│   ├── README.md           # Este archivo
│   ├── arquitectura.md     # Diseño técnico
│   └── guia_rapida.md      # Inicio rápido
│
├── examples/               # Ejemplos de código
│   ├── 01_entrenamiento_basico.py
│   ├── 02_inferencia_imagen.py
│   └── 03_visualizacion.py
│
├── models/                 # Arquitectura del modelo
│   └── deepset.py
│
├── scripts/                # Scripts de pipeline
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── utils/                  # Utilidades
│   ├── dataset.py
│   └── metrics.py
│
└── data/                   # Datos (no en git)
    ├── raw/
    └── processed/
```
