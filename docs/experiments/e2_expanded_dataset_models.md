# E2: dataset expandido y modelos recientes

## Estado

Integración completada y evaluación exploratoria realizada. La expansión V3
ya no está pendiente de exportación: las 360 regiones seleccionadas están
organizadas localmente con `naip.tif` y `nlcd_raw.tif`.

## Dataset

El manifest de seis clases generado el 25 de junio de 2026 contiene:

| Propiedad | Valor |
|---|---:|
| Chips | 24,785 |
| Regiones totales | 485 |
| Regiones V3 | 360 |
| Regiones train | 388 |
| Regiones validation | 48 |
| Regiones test | 49 |

Clases:

```text
tree, low_vegetation, crop, barren, water, urban
```

El split de referencia es geográfico 80/10/10 con seed 42 y está registrado en
`configs/e2/e2_6class_region_split_80_10_10_seed42.json`. Su algoritmo
balancea suma de targets, chips casi puros, clases dominantes y número de chips.

## Features locales

Para los 24,785 chips se extrajeron:

- 196 tokens espaciales DINOv3 por chip, en una cuadrícula 14 × 14;
- CLS y cuatro register tokens;
- pooler global.

Los arrays ocupan varios GB y permanecen fuera de Git. Los archivos de metadata
y cada configuración de corrida se conservan localmente junto a los artefactos.

## Modelos comparados

### Split-attention

Resume por separado los tokens especiales y los tokens espaciales mediante
attention pooling, concatena ambos descriptores y predice las seis
proporciones.

### DINOv3 last-block

Usa la misma cabeza general, pero permite ajustar el último bloque del
backbone. Esta variante es más costosa y constituye el mejor resultado
exploratorio actual.

## Resultados

| Corrida | Épocas completadas | Checkpoint evaluado | Val MAE | Val Pearson | Test MAE | Test Pearson |
|---|---:|---|---:|---:|---:|---:|
| split-attention 6 clases | 50 | best, época 20 | 0.04224 | 0.90314 | 0.05032 | 0.90326 |
| DINOv3 last-block | 30 | best, época 10 | 0.04134 | 0.90094 | 0.04549 | 0.91151 |
| split-attention robust loss | 30 | best, época 10 | 0.05005 | 0.89841 | 0.05065 | 0.91398 |

El entrenamiento de 100 épocas de split-attention alcanzó su mejor validación
en la época 20; evaluar el checkpoint final empeoró el MAE. La selección debe
seguir realizándose solo con validación.

## Interpretación

La expansión geográfica coincide con una mejora importante frente al baseline
token-only inicial, pero no permite atribuir toda la ganancia a la arquitectura:
también cambiaron el tamaño del dataset y el protocolo experimental.

El resultado de test es exploratorio y ya fue consultado durante varias
comparaciones. No debe presentarse como estimación final de generalización.

## Decisión

- Conservar DINOv3 last-block como candidato principal.
- Conservar split-attention como baseline eficiente sobre features cacheados.
- No adoptar todavía la robust loss probada.
- No avanzar a una afirmación final hasta repetir con múltiples semillas o
  GroupKFold geográfico sobre las 485 regiones.
- Reservar regiones nuevas para un test final que no intervenga en decisiones.

Las métricas compactas también están en
`outputs/e2/results_summary.yaml`. Checkpoints, logs, predicciones y arrays
permanecen exclusivamente en local.
