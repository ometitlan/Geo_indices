# Bitácora de experimentos

Esta carpeta registra qué se probó, con qué datos, qué resultado produjo y qué
decisión se tomó. Los artefactos completos permanecen en `outputs/` local.

## Estado por etapa

| Etapa | Estado | Resultado |
|---|---|---|
| E0 | Completada | Exportación NAIP/NLCD y alineación espacial verificadas |
| E1 | Completada como baseline | Regresión de cuatro proporciones por chip |
| E2 | Activa | Taxonomía multiclase, expansión a 485 regiones y modelos DINOv3 |
| E3 | Planeada | Predicción densa con validación espacial independiente |

## Registros E1

- `e1_chip_proportions.md`: baseline chip-level de cuatro clases.

## Registros E2: datos y taxonomía

- `e2_dataset_taxonomy.md`: definición de taxonomías de 4, 6 y 8 clases.
- `e2_dataset_expansion_v2.md`: expansión intermedia de AOI.
- `e2_dataset_expansion_v3.md`: screening y selección de 360 regiones.
- `e2_expanded_dataset_models.md`: integración de V3, manifest de 485
  regiones y corridas recientes.
- `e2_barren_subtypes_v1.md`: la división plana de `barren` en tres
  subtipos no se adopta.

## Registros E2: modelos

- `e2_feature_baselines_validation.md`: baselines sobre features globales.
- `e2_token_only_weak_supervision.md`: primera cabeza token-level.
- `e2_token_groupkfold_v1.md`: baseline geográfico de cinco folds.
- `e2_token_global_prior_v1.md`: prior global; mejora pequeña con fallos de
  calibración en clases difíciles.
- `e2_token_global_channel_gate_v1.md`: completado; mejora MAE, pero degrada
  Pearson y chips mixtos.
- `e2_global_block_ablation_e50.md`: completado; `pooler` fue el candidato
  más equilibrado entre los bloques globales.

## Registro E3

- `e3_dense_superresolution.md`: alcance, baselines y criterios de término.

## Resultado vigente

El baseline token-only de cinco folds sobre 78 regiones obtuvo MAE OOF
`0.06435`. Después de integrar V3, una corrida exploratoria con 485 regiones
y el último bloque DINOv3 entrenable obtuvo MAE `0.04134` en validación y
`0.04549` en test exploratorio.

La comparación no es directa: cambian el dataset, el protocolo y la
arquitectura. El resultado expandido debe confirmarse con GroupKFold o
múltiples semillas y un holdout geográfico no consultado.

## Regla para nuevos experimentos

Cada experimento que pueda influir en una decisión debe conservar:

1. pregunta e hipótesis;
2. versión del dataset, clases y política del split;
3. arquitectura, loss e hiperparámetros;
4. MAE, RMSE, Pearson, sesgo y accuracy dominante;
5. resultados por clase, pureza y región;
6. limitaciones y afirmaciones que no están justificadas;
7. comando de reproducción y ubicación local de artefactos;
8. decisión final: adoptar, descartar o repetir.

No mezclar etapas ni sobrescribir corridas existentes.
