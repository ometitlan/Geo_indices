# Evidencia técnica seleccionada de E2

Esta carpeta conserva únicamente resultados que siguen siendo útiles para
entender o reproducir la línea de cobertura terrestre.

## Datos

- `e2_dataset_taxonomy.md`: taxonomía local de seis clases.
- `e2_dataset_expansion_v3.md`: screening y selección de 360 regiones.
- `e2_expanded_dataset_models.md`: integración de 485 regiones.

## Modelos

- `e2_feature_baselines_validation.md`: controles sobre features congelados.
- `e2_token_only_weak_supervision.md`: formulación token-level.
- `e2_token_groupkfold_v1.md`: evaluación geográfica de cinco folds.

Resultado de referencia: MAE OOF `0.06435` sobre 78 regiones. En la base
expandida, el último bloque DINOv3 obtuvo MAE de validación `0.04134`; su test
es exploratorio y ya fue consultado.

Los intentos no adoptados y sus figuras se retiraron de la rama principal. El
historial de Git permite recuperarlos si alguna pregunta futura lo exige.