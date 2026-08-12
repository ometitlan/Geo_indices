# E2 - Token Global Channel Gate V1

## Estado

Completado. El experimento se entreno con los mismos cinco folds geograficos
del baseline token-only.

## Pregunta

El prior global uniforme mejoro muy poco el promedio, pero empeoro `tree` y
`barren` puros. La pregunta ahora es:

> Puede el descriptor global DINOv3 ayudar si modula canales locales de cada
> token, en vez de sumar logits de clase iguales para todos los tokens?

## Hipotesis

El global tiene informacion util sobre el contexto del chip, pero no debe
decidir clases directamente. Si lo usamos como gate de canales, cada token
mantiene su evidencia local:

```text
h_t = shared_hidden(token_t)
g = tanh(global_encoder(global_feature))
h'_t = h_t * (1 + alpha * g)
logits_t = classifier(h'_t)
p_chip = mean_t(softmax(logits_t))
```

En esta version:

- `g` no tiene dimension de clase; tiene dimension del hidden local.
- `alpha` queda acotado a `0.25` e inicia en `0.05`.
- DINOv3 sigue congelado.
- La supervision sigue siendo debil: solo proporciones por chip.
- Los folds son exactamente los mismos de `e2_6class_token_groupkfold_v1`.

## Por que esta arquitectura es mejor candidata que el prior

El prior anterior hacia:

```text
logits_t = local_logits_t + alpha * global_class_prior
```

Ese prior se sumaba igual a todos los tokens. Si el chip parecia urbano, todos
los tokens recibian empuje urbano, incluso los que localmente parecian agua,
arbol o suelo.

El channel gate hace algo distinto:

```text
h'_t = h_t * (1 + alpha * g)
```

El mismo `g` cambia la lectura de canales, pero la respuesta final depende de
`h_t`. Dos tokens del mismo chip pueden terminar con logits diferentes porque
sus features locales son diferentes.

## Criterio de adopcion

No basta con bajar MAE global. Se adopta solo si cumple:

1. MAE OOF global menor o igual al token-only.
2. Pearson de `barren` igual o mayor que el token-only.
3. Sesgo negativo de `barren` no aumenta.
4. Chips `barren >= 0.98` no bajan su fraccion correcta ni su acuerdo token.
5. Chips `tree >= 0.98` no empeoran.
6. La mejora aparece en varios folds, no solo en uno.

Baseline token-only:

```text
MAE global:       0.06435
Pearson macro:    0.78865
barren MAE:       0.09313
barren Pearson:   0.55685
barren sesgo:    -0.00936
barren puro pred: 0.5053
barren puro token agreement: 0.5212
tree puro pred:   0.5697
tree puro token agreement: 0.6348
```

## Comandos

Primero preparar sin entrenar:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_global_channel_gate_v1 `
  --folds-from outputs\e2\cross_validation\e2_6class_token_groupkfold_v1\folds.json `
  --global-feature-dir data\processed\e2\features\e2_6class_dinov3_vitl14_enhanced `
  --global-fusion channel_gate `
  --global-max-scale 0.25 `
  --global-initial-scale 0.05 `
  --epochs 30 `
  --batch-size 64 `
  --device cuda `
  --prepare-only
```

Entrenar:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_global_channel_gate_v1 `
  --folds-from outputs\e2\cross_validation\e2_6class_token_groupkfold_v1\folds.json `
  --global-feature-dir data\processed\e2\features\e2_6class_dinov3_vitl14_enhanced `
  --global-fusion channel_gate `
  --global-max-scale 0.25 `
  --global-initial-scale 0.05 `
  --epochs 30 `
  --batch-size 64 `
  --device cuda
```

Comparar contra token-only:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\compare_e2_global_context_oof.py `
  --candidate outputs\e2\cross_validation\e2_6class_token_global_channel_gate_v1 `
  --candidate-label "Tokens + channel gate"
```

## Artefactos esperados

```text
outputs/e2/cross_validation/e2_6class_token_global_channel_gate_v1/
outputs/e2/cross_validation/e2_6class_token_global_channel_gate_v1/comparison_token_only/
```

## Resultados

Comparacion contra `e2_6class_token_groupkfold_v1`:

| Metrica | Token-only | Channel gate | Cambio |
|---|---:|---:|---:|
| MAE global | 0.06435 | 0.06294 | -0.00141 |
| RMSE global | 0.18209 | 0.18536 | +0.00327 |
| Accuracy dominante | 0.81311 | 0.82028 | +0.00717 |
| Pearson macro | 0.78865 | 0.78493 | -0.00371 |

Por clase:

| Clase | MAE token-only | MAE channel gate | Pearson token-only | Pearson channel gate | Sesgo channel gate |
|---|---:|---:|---:|---:|---:|
| tree | 0.03961 | 0.04033 | 0.64444 | 0.63180 | +0.00561 |
| low_vegetation | 0.15274 | 0.14823 | 0.71780 | 0.71727 | -0.00482 |
| crop | 0.04896 | 0.04881 | 0.86641 | 0.86366 | +0.01157 |
| barren | 0.09313 | 0.09027 | 0.55685 | 0.54890 | -0.01548 |
| water | 0.01736 | 0.01665 | 0.96778 | 0.96885 | +0.00260 |
| urban | 0.03430 | 0.03335 | 0.97861 | 0.97913 | +0.00051 |

Chips casi puros:

| Clase | Fraccion token-only | Fraccion channel gate | Acuerdo token-only | Acuerdo channel gate |
|---|---:|---:|---:|---:|
| tree | 0.5697 | 0.5965 | 0.6348 | 0.6396 |
| barren | 0.5053 | 0.5148 | 0.5212 | 0.5299 |
| water | 0.9650 | 0.9733 | 0.9774 | 0.9840 |
| urban | 0.9882 | 0.9911 | 0.9915 | 0.9934 |

Por pureza:

| Grupo | MAE token-only | MAE channel gate | Cambio |
|---|---:|---:|---:|
| Todos | 0.06435 | 0.06294 | -0.00141 |
| Pureza >= 0.8 | 0.05375 | 0.05102 | -0.00273 |
| Mixtos < 0.8 | 0.11221 | 0.11677 | +0.00456 |
| Muy mixtos < 0.6 | 0.11557 | 0.12146 | +0.00589 |

Escala global final:

```text
0.0764 +/- 0.0071
```

## Lectura

La arquitectura cumple una parte importante de la hipotesis: mejora los chips
casi puros de `tree` y `barren`, justo donde el prior global uniforme fallaba.
Tambien mejora MAE global y accuracy dominante.

Pero no cumple todos los criterios de adopcion:

- Pearson macro baja.
- Pearson de `barren` baja de `0.55685` a `0.54890`.
- El sesgo negativo de `barren` aumenta de `-0.00936` a `-0.01548`.
- Los chips mixtos empeoran en MAE.

## Decision

No adoptarlo todavia como arquitectura final, pero si conservarlo como la
mejor direccion de fusion global hasta ahora.

Frente al prior global uniforme, el channel gate corrige el problema mas
grave: ya no destruye `tree` y `barren` puros. El problema restante esta en
mezclas y calibracion, no en la idea de usar global context.

## Siguiente ajuste recomendado

Mantener `channel_gate`, pero agregar regularizacion especifica:

1. `context dropout`: apagar el global en una fraccion de batches para evitar
   dependencia de contexto global.
2. Menor `alpha`, por ejemplo `max_scale=0.15`, `initial_scale=0.03`.
3. Evaluar si los bloques globales `pooler` y `max` causan atajos; probar
   `mean + std` como descriptor global mas estable.
4. No seguir con arquitectura hasta complementar datos de `barren` y `tree`;
   el resultado ya sugiere que el cuello de botella fuerte es diversidad.
