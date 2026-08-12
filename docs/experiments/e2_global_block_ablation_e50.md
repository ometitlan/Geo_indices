# E2 Global Block Ablation E50

## Estado

Completado. Las cuatro variantes corrieron 50 epocas por fold. No hubo early
stopping; cada fold guardo `best.pt` segun MAE de validacion.

## Resultado corto

El mejor candidato balanceado es `pooler`. No tiene el menor MAE absoluto, pero
es el unico que mejora simultaneamente MAE global, accuracy dominante, Pearson
macro, `barren` MAE, `barren` Pearson y comportamiento de `barren` puro sin
usar todos los bloques globales.

No adopto todavia el descriptor completo `pooler,mean,max,std`: mejora algunos
chips puros, sobre todo `tree`, pero empeora RMSE global, Pearson macro y
Pearson de `barren`.

La advertencia importante es que todas las variantes con contexto global
empeoran algo los chips mixtos. El gate global ayuda a reconocer contextos
dominados por una clase, pero tiende a reducir diversidad token-level dentro
del chip.

## Tabla principal OOF

Comparacion contra `e2_6class_token_groupkfold_v1`.

| Variante | MAE | Delta MAE | RMSE | Delta RMSE | Acc dom | Delta acc | Pearson | Delta Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| token-only | 0.06435 | - | 0.18209 | - | 0.81311 | - | 0.78865 | - |
| pooler | 0.06262 | -0.00173 | 0.18231 | +0.00022 | 0.81958 | +0.00647 | 0.79075 | +0.00210 |
| mean | 0.06257 | -0.00178 | 0.18252 | +0.00043 | 0.81599 | +0.00289 | 0.78839 | -0.00026 |
| mean,std | 0.06329 | -0.00106 | 0.18302 | +0.00092 | 0.81713 | +0.00402 | 0.78911 | +0.00046 |
| all | 0.06280 | -0.00155 | 0.18635 | +0.00426 | 0.81897 | +0.00586 | 0.78503 | -0.00362 |

## Barren y Tree

`barren` es la clase critica. `mean` baja mas el MAE de `barren`, pero falla
en chips puros de `barren` y `tree`. `pooler` es mas consistente.

| Clase | Metrica | token-only | pooler | mean | mean,std | all |
|---|---|---:|---:|---:|---:|---:|
| barren | MAE | 0.09313 | 0.09174 | 0.08876 | 0.09134 | 0.08935 |
| barren | Pearson | 0.55685 | 0.56249 | 0.56373 | 0.55793 | 0.54643 |
| barren | sesgo | -0.00936 | -0.00906 | -0.01424 | -0.01056 | -0.01738 |
| tree | MAE | 0.03961 | 0.03971 | 0.03947 | 0.04063 | 0.04020 |
| tree | Pearson | 0.64444 | 0.64192 | 0.63206 | 0.64114 | 0.64006 |
| tree | sesgo | +0.00453 | +0.00461 | +0.00153 | +0.00680 | +0.00654 |

## Chips casi puros

En chips `barren` puros, `pooler` sube la fraccion predicha correcta de 0.5053
a 0.5397 y el acuerdo token-level de 0.5212 a 0.5513. Eso es una mejora real
en el fallo que estabamos viendo: el modelo token-only descompone demasiados
chips puros como mezcla.

| Clase | Metrica | token-only | pooler | mean | mean,std | all |
|---|---|---:|---:|---:|---:|---:|
| barren | fraccion correcta predicha | 0.5053 | 0.5397 | 0.5027 | 0.5241 | 0.5052 |
| barren | acuerdo de tokens | 0.5212 | 0.5513 | 0.5069 | 0.5393 | 0.5128 |
| barren | chips con prediccion < 0.8 | 0.7259 | 0.6397 | 0.6810 | 0.6517 | 0.6466 |
| barren | chips con acuerdo token < 0.8 | 0.5810 | 0.5345 | 0.6069 | 0.5448 | 0.5603 |
| tree | fraccion correcta predicha | 0.5697 | 0.5832 | 0.5135 | 0.6171 | 0.6438 |
| tree | acuerdo de tokens | 0.6348 | 0.6349 | 0.5700 | 0.6844 | 0.6848 |
| tree | chips con prediccion < 0.8 | 0.8148 | 0.6914 | 0.8395 | 0.6914 | 0.5679 |
| tree | chips con acuerdo token < 0.8 | 0.5432 | 0.4691 | 0.5556 | 0.3951 | 0.3580 |

## Pureza y mezclas

El costo del contexto global aparece aqui: baja el error en chips dominados por
una clase, pero empeora los chips mixtos. Tambien baja el numero medio de
clases argmax en chips mixtos, lo que sugiere que el gate global hace la
prediccion token-level mas uniforme o menos diversa.

| Variante | MAE chips >= 0.8 | MAE chips < 0.8 | MAE histograma duro | acuerdo token puro | clases argmax en mixtos |
|---|---:|---:|---:|---:|---:|
| token-only | 0.05375 | 0.11221 | 0.06359 | 0.88407 | 2.32625 |
| pooler | 0.05107 | 0.11477 | 0.06262 | 0.89031 | 2.13851 |
| mean | 0.05152 | 0.11247 | 0.06290 | 0.88657 | 2.26979 |
| mean,std | 0.05226 | 0.11312 | 0.06324 | 0.88770 | 2.13031 |
| all | 0.05061 | 0.11788 | 0.06349 | 0.88872 | 2.05840 |

## Epocas y escala global

Cada fold corrio 50 epocas. Las mejores epocas fueron tempranas en varios
folds, pero eso no es early stopping; solo indica que el mejor checkpoint
segun validacion ocurrio antes de la epoca final.

| Variante | Epocas corridas por fold | Mejor epoca por fold | escala global media |
|---|---|---|---:|
| pooler | [50, 50, 50, 50, 50] | [18, 3, 7, 30, 36] | 0.0826 |
| mean | [50, 50, 50, 50, 50] | [19, 13, 7, 35, 36] | 0.0878 |
| mean,std | [50, 50, 50, 50, 50] | [18, 13, 7, 5, 23] | 0.0764 |
| all | [50, 50, 50, 50, 50] | [17, 13, 7, 11, 47] | 0.0809 |

## Decision

No seguir con `all` como default. Para el siguiente experimento usar `pooler`
como contexto global compacto, pero con una regularizacion que proteja chips
mixtos.

Siguiente prueba recomendada:

- `channel_gate` con `--global-feature-blocks pooler`.
- Bajar `global_max_scale` de 0.25 a 0.10 o 0.15.
- Agregar penalizacion suave de entropia token-level para favorecer tokens mas
  decisivos bajo la restriccion de proporcion agregada.
- Comparar explicitamente pure/mixed y no solo MAE global.

La razon: el problema actual ya no es si el contexto global sirve; si sirve en
puros. El problema es evitar que el contexto global aplaste la diversidad
necesaria para explicar mezclas.

## Pregunta

El `channel_gate` con los cuatro bloques globales mejoro ligeramente el MAE
global y los chips casi puros, pero no mejoro claramente `barren` ni Pearson.
La duda es si todos los bloques globales ayudan o si alguno introduce un atajo
composicional que comprime clases dificiles.

Este experimento separa el descriptor global DINOv3 en bloques:

- `pooler`: resumen global tipo CLS/pooler del ViT.
- `mean`: promedio de los 196 tokens espaciales.
- `max`: activacion maxima por canal entre tokens espaciales.
- `std`: variabilidad por canal entre tokens espaciales.

Todos los modelos conservan la misma parte token-level:

```text
h_t = shared_hidden(token_t)
gate = tanh(global_encoder(selected_global_blocks))
h'_t = h_t * (1 + alpha * gate)
p_chip = mean(softmax(classifier(h'_t)), tokens)
```

La supervision sigue siendo debil: se compara la proporcion agregada del chip
contra el vector NLCD. No hay ground truth por token.

## Diseno

Se reutilizan exactamente los folds geograficos del baseline token-only:

```text
outputs/e2/cross_validation/e2_6class_token_groupkfold_v1/folds.json
```

Cada variante entrena cinco modelos, uno por fold, durante 50 epocas por fold.
`best.pt` se selecciona por MAE de validacion del fold. El test de referencia
sigue fuera de esta comparacion.

Variantes:

| Experimento | Bloques globales | Por que importa |
|---|---|---|
| `e2_6class_token_global_gate_pooler_e50` | `pooler` | Mide si el resumen CLS basta como contexto global compacto. |
| `e2_6class_token_global_gate_mean_e50` | `mean` | Mide si el promedio espacial de tokens aporta contexto mas estable. |
| `e2_6class_token_global_gate_mean_std_e50` | `mean,std` | Agrega heterogeneidad sin usar maximos extremos. |
| `e2_6class_token_global_gate_all_e50` | `pooler,mean,max,std` | Repite el modelo completo con 50 epocas para compararlo limpiamente. |

## Comando recomendado

Desde la raiz del repo:

```powershell
.\scripts\e2\run_e2_global_block_ablation.ps1 -Epochs 50 -Device cuda
```

El script entrena las cuatro variantes y despues ejecuta la comparacion contra
el baseline token-only para cada una.

Comando equivalente para una sola variante:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_global_gate_mean_std_e50 `
  --folds-from outputs\e2\cross_validation\e2_6class_token_groupkfold_v1\folds.json `
  --global-feature-dir data\processed\e2\features\e2_6class_dinov3_vitl14_enhanced `
  --global-fusion channel_gate `
  --global-feature-blocks mean,std `
  --global-max-scale 0.25 `
  --global-initial-scale 0.05 `
  --epochs 50 `
  --batch-size 64 `
  --device cuda `
  --resume
```

Despues:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\compare_e2_global_context_oof.py `
  --candidate outputs\e2\cross_validation\e2_6class_token_global_gate_mean_std_e50 `
  --candidate-label "Gate mean+std"
```

## Artefactos esperados

Cada variante guarda:

```text
outputs/e2/cross_validation/<experiment_name>/
  metadata.json
  folds.json
  report.md
  metrics/oof.json
  metrics/pure_chip_behavior.json
  predictions/oof.npz
  figures/oof_scatter.png
  figures/oof_calibration.png
  figures/oof_pure_mixed.png
  figures/cv_fold_metrics.png
  figures/cv_per_class_mae.png
  figures/cv_pure_chip_behavior.png
  comparison_token_only/
    comparison.json
    report.md
    figures/metric_comparison.png
    figures/pure_class_comparison.png
    figures/barren_scatter_comparison.png
    figures/fold_diagnostics.png
```

## Criterio de decision

Una variante solo se considera mejor si cumple la mayoria de estos puntos:

- Baja el MAE OOF global contra `e2_6class_token_groupkfold_v1`.
- No baja Pearson macro.
- Mejora o conserva `barren` en MAE, Pearson y sesgo.
- Mejora chips casi puros de `barren` y `tree`, no solo el promedio global.
- No empeora chips mixtos.
- No depende de un solo fold.

Si `mean,std` mejora los puros sin deteriorar mixed, es una senal de que el
contexto global debe usarse como modulador regularizado, no como clasificador
global. Si `pooler` o `all` empeoran `barren`, conviene evitar esa informacion
global o usar dropout de bloques en el siguiente experimento.
