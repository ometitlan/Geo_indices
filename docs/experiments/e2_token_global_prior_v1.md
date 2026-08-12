# E2 - Contexto global DINOv3 como prior de clase

## Resumen

Este experimento responde una pregunta concreta:

> Puede un descriptor global de DINOv3 mejorar la clasificacion local de los
> 196 tokens sin destruir la interpretacion espacial?

La respuesta corta es: **ayuda un poco en promedio, pero la fusion probada no
es adecuada como arquitectura final**. El prior global mejora MAE y Pearson
agregados, pero hace peores los chips casi puros de `tree` y `barren`.

La conclusion importante no es que los features globales sean inutiles. La
conclusion es que **no conviene sumar la misma decision global a todos los
tokens**.

## Por que no mezclamos chips artificiales todavia

La intuicion sobre la mezcla sintetica es correcta. Los targets se pueden
mezclar linealmente:

```text
y_mix = lambda * y_A + (1 - lambda) * y_B
```

La media de tokens tambien se podria combinar de esa manera. Sin embargo, el
descriptor global usado aqui contiene:

```text
[pooler_output, token_mean, token_max, token_std]
```

Solo `token_mean` es lineal. `pooler_output`, `token_max` y `token_std` no se
pueden reconstruir exactamente combinando los descriptores de dos chips.
Mezclar esos vectores produciria un feature que no necesariamente corresponde
a ninguna imagen que DINOv3 pudiera observar.

Por eso este experimento usa solamente chips reales. La mezcla sintetica queda
pospuesta hasta definir una representacion y una arquitectura compatibles con
esa operacion.

## Datos y validacion

- Dataset: `data/processed/e2/chips_e2_6class.jsonl`.
- Chips OOF evaluados: 11,429.
- Regiones de desarrollo: 70.
- Regiones de test excluidas: 8.
- Validacion: Group K-Fold geografico de cinco folds.
- Los folds son exactamente los mismos del baseline token-only.
- Clases: `tree`, `low_vegetation`, `crop`, `barren`, `water`, `urban`.
- Pureza usada para el diagnostico local: fraccion real >= 0.98.

Usar los mismos folds y chips permite atribuir las diferencias a la
arquitectura, no a una particion mas facil.

## Features DINOv3

### Features locales

Cada chip de 224 x 224 produce una cuadricula de 14 x 14:

```text
196 tokens x 384 dimensiones
```

Cada token esta contextualizado por el transformer. Aunque representa una
zona local de 16 x 16 pixeles, ya contiene informacion del resto del chip.

### Feature global

Por chip se usa un vector de 1,536 dimensiones:

```text
pooler_output: 384
token_mean:    384
token_max:     384
token_std:     384
total:        1536
```

Los cuatro bloques tienen escalas estadisticas distintas. Por ello se aplica
`LayerNorm` a cada bloque por separado antes de introducirlos a la cabeza
global.

## Arquitectura probada

La cabeza local sigue siendo compartida por los 196 tokens:

```text
token -> LayerNorm -> Linear(384, 128) -> GELU -> Dropout
      -> Linear(128, 6) -> logits locales
```

El descriptor global produce un prior de seis clases:

```text
global -> normalizacion por bloque -> Linear(1536, 128)
       -> GELU -> Dropout -> Linear(128, 6) -> prior global
```

La fusion es:

```text
L_t = local_head(token_t)
G   = global_head(global_feature)

L'_t = L_t + alpha * center(G)
p_t  = softmax(L'_t)

p_chip = mean_t(p_t)
```

`alpha` es un escalar aprendible:

- inicial: 0.10;
- maximo permitido: 0.50;
- media final entre folds: 0.1280 +/- 0.0181.

El modelo tiene 249,101 parametros entrenables. DINOv3 permanece congelado.

## Como interpretar esta fusion

El prior global puede decir, por ejemplo, que el chip completo parece
principalmente urbano. Esa preferencia se suma a los 196 tokens.

Esto es util cuando el contexto corrige una ambiguedad local. El problema es
que el prior no distingue posiciones: aplica la misma correccion a una
carretera, un arbol y una parcela dentro del chip. Por ello puede aprender la
composicion frecuente de una region sin mejorar realmente la evidencia local.

## Resultado global

![Comparacion de metricas](figures/e2_token_global_prior_v1/metric_comparison.png)

| Metrica | Solo tokens | Prior global | Cambio |
|---|---:|---:|---:|
| MAE | 0.06435 | 0.06347 | -0.00088 |
| RMSE | 0.18209 | 0.17898 | -0.00311 |
| Accuracy dominante | 0.81311 | 0.81573 | +0.00262 |
| Pearson macro | 0.78865 | 0.79109 | +0.00244 |

La mejora de MAE es aproximadamente 1.4%. Existe, pero es pequena.

## Resultado por clase

| Clase | MAE tokens | MAE global | Pearson tokens | Pearson global | Sesgo global |
|---|---:|---:|---:|---:|---:|
| tree | 0.03961 | 0.03918 | 0.64444 | 0.64966 | +0.00179 |
| low_vegetation | 0.15274 | 0.14965 | 0.71780 | 0.73633 | +0.01571 |
| crop | 0.04896 | 0.04756 | 0.86641 | 0.87389 | +0.00114 |
| barren | 0.09313 | 0.09177 | 0.55685 | 0.53893 | -0.02084 |
| water | 0.01736 | 0.01727 | 0.96778 | 0.96998 | +0.00110 |
| urban | 0.03430 | 0.03539 | 0.97861 | 0.97774 | +0.00110 |

El prior ayuda sobre todo a `low_vegetation` y `crop`. En `barren`, MAE baja
ligeramente, pero Pearson empeora y el sesgo negativo aumenta. El modelo
subestima las fracciones altas de barren.

## Dispersion de barren

![Dispersion barren](figures/e2_token_global_prior_v1/barren_scatter_comparison.png)

La diagonal representa una prediccion perfecta. El panel global concentra mas
predicciones cerca de valores bajos. Esto reduce algunos errores promedio,
pero comprime la variacion y explica la perdida de Pearson:

```text
Pearson barren: 0.5569 -> 0.5389
sesgo barren:   -0.0094 -> -0.0208
```

## Chips casi puros

![Comportamiento puro](figures/e2_token_global_prior_v1/pure_class_comparison.png)

Esta grafica es mas importante que el pequeno cambio de MAE global. En un chip
con target >= 0.98 esperamos que la salida agregada y la mayoria de tokens
reconozcan la misma clase.

| Clase | Chips | Fraccion tokens | Fraccion global | Acuerdo tokens | Acuerdo global |
|---|---:|---:|---:|---:|---:|
| tree | 81 | 0.5697 | 0.4842 | 0.6348 | 0.4815 |
| low_vegetation | 1,985 | 0.7610 | 0.7925 | 0.7885 | 0.8291 |
| crop | 579 | 0.8168 | 0.8082 | 0.8413 | 0.8485 |
| barren | 580 | 0.5053 | 0.4560 | 0.5212 | 0.4682 |
| water | 1,366 | 0.9650 | 0.9667 | 0.9774 | 0.9826 |
| urban | 2,954 | 0.9882 | 0.9889 | 0.9915 | 0.9933 |

El contexto global beneficia las clases abundantes. Para `tree` y `barren`,
que tienen menos ejemplos y mayor diversidad visual, aumenta la tendencia a
inventar mezclas incluso en escenas casi puras.

Esto respalda la hipotesis de que la base actual no cubre bien toda la
variabilidad de esas clases. Tambien muestra que una rama global libre puede
amplificar el desbalance en vez de resolverlo.

## Variacion geografica

![Diagnostico por fold](figures/e2_token_global_prior_v1/fold_diagnostics.png)

La mejora de MAE aparece en casi todos los folds, pero es pequena. La mejor
epoca del fold 1 cambia de 17 a 2 cuando se agrega contexto global. Ese
comportamiento indica que el descriptor global encuentra rapidamente una
regla util para esa geografia, pero luego empieza a sobreajustarla.

## Decision

No se adopta el prior global uniforme como arquitectura final.

Se conserva como ablacion porque demuestra dos cosas:

1. Los features globales contienen informacion complementaria.
2. Una decision global sumada por igual a todos los tokens perjudica la
   individualizacion de clases escasas.

## Siguiente arquitectura

El siguiente candidato debe usar el descriptor global para **modular evidencia
local**, no para imponer directamente logits de clase.

La opcion recomendada es un `channel gate` residual:

```text
h_t = local_encoder(token_t)
g   = tanh(global_encoder(global_feature))

h'_t = h_t * (1 + alpha * g)
logits_t = classifier(h'_t)
p_chip = mean_t(softmax(logits_t))
```

Propiedades buscadas:

- `g` selecciona canales del feature local, no clases finales;
- cada token responde distinto porque tiene un `h_t` distinto;
- `alpha` debe estar acotado, inicialmente cerca de cero;
- aplicar `context dropout` durante entrenamiento obliga al modelo a seguir
  funcionando sin la rama global;
- comparar `pooler`, `mean`, `mean + std` y los cuatro bloques para detectar
  si `max` o `pooler` introducen atajos geograficos.

El criterio de adopcion no sera solo menor MAE global. Tambien debe:

- no reducir el acuerdo token de `tree` y `barren` puros;
- mejorar o mantener Pearson de barren;
- no aumentar el sesgo negativo de barren;
- mostrar una mejora consistente entre folds.

## Reproduccion

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_globalprior_groupkfold_v1 `
  --folds-from outputs\e2\cross_validation\e2_6class_token_groupkfold_v1\folds.json `
  --global-feature-dir data\processed\e2\features\e2_6class_dinov3_vitl14_enhanced `
  --epochs 30 `
  --batch-size 64 `
  --device cuda
```

Comparacion:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\compare_e2_global_context_oof.py
```

Artefactos:

```text
outputs/e2/cross_validation/e2_6class_token_globalprior_groupkfold_v1/
outputs/e2/cross_validation/e2_6class_token_globalprior_groupkfold_v1/comparison_token_only/
```
