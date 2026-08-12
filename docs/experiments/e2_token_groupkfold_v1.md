# E2 Token Group K-Fold V1

**Estado:** completado
**Fecha:** 2026-06-14
**Experimento:** `e2_6class_token_groupkfold_v1`

## Graficas Incluidas

Las graficas de este documento estan almacenadas junto al Markdown en:

```text
docs/experiments/figures/e2_token_groupkfold_v1/
```

No es necesario buscarlas en `outputs/`. Este documento muestra:

1. [Metricas por fold](figures/e2_token_groupkfold_v1/cv_fold_metrics.png).
2. [MAE por clase y fold](figures/e2_token_groupkfold_v1/cv_per_class_mae.png).
3. [MAE y RMSE OOF por clase](figures/e2_token_groupkfold_v1/oof_per_class.png).
4. [Dispersion real contra predicha por clase](figures/e2_token_groupkfold_v1/oof_scatter.png).
5. [Calibracion por clase](figures/e2_token_groupkfold_v1/oof_calibration.png).
6. [Error en chips puros y mixtos](figures/e2_token_groupkfold_v1/oof_pure_mixed.png).
7. [Comportamiento token en chips casi puros](figures/e2_token_groupkfold_v1/cv_pure_chip_behavior.png).
8. [MAE por region geografica](figures/e2_token_groupkfold_v1/oof_region_mae.png).

En VS Code deben verse al abrir la vista previa de Markdown con
`Ctrl+Shift+V`. En el editor de texto se muestra la ruta, no la imagen
renderizada.

## Resumen Ejecutivo

Este experimento evalua una cabeza compartida que clasifica individualmente
los 196 tokens espaciales DINOv3 de cada chip. Las 196 distribuciones se
promedian para producir la composicion de seis clases del chip.

La evaluacion usa 5-fold cross-validation geografica. No es un solo modelo
que cambia de validacion: son cinco modelos independientes, entrenados desde
cero. Cada region aparece exactamente una vez en validacion y su prediccion
OOF procede de un modelo que nunca entreno con esa region.

Resultado principal:

- MAE OOF global: `0.0643`, aproximadamente 6.4 puntos porcentuales por clase.
- MAE medio entre folds: `0.0641 +/- 0.0140`.
- Accuracy de clase dominante: `0.8131`.
- Los chips mixtos siguen siendo mucho mas dificiles: MAE `0.1122`.
- `water` y `urban` generalizan bien.
- `tree` tiene poca cobertura pura y calibracion deficiente.
- `barren` es el fallo estructural mas claro: aun en chips puros suele
  descomponerse como mezcla.

**Decision:** usar estos mismos folds geograficos como protocolo base para
comparar los siguientes modelos. No seleccionar modelos solo por MAE global;
tambien se deben revisar MAE por clase, chips mixtos y acuerdo token en chips
puros.

## 1. Pregunta Del Experimento

En el split inicial observamos que algunos chips casi puros eran predichos
como mezclas. Queriamos distinguir entre dos posibilidades:

1. El problema era una particion de validacion desafortunada.
2. El problema era estable y reflejaba limitaciones del dataset, las etiquetas
   o el modelo.

La pregunta concreta fue:

> Si rotamos completamente las regiones de validacion, se mantiene el error de
> individualizacion, especialmente para `tree` y `barren`?

## 2. Que Significa Cross-Validation Aqui

Las 70 regiones de desarrollo se dividen en cinco grupos geograficos. Para
cada fold se crea un modelo nuevo:

| Modelo | Entrena con | Valida con |
|---|---|---|
| Fold 1 | Grupos 2, 3, 4 y 5 | Grupo 1 |
| Fold 2 | Grupos 1, 3, 4 y 5 | Grupo 2 |
| Fold 3 | Grupos 1, 2, 4 y 5 | Grupo 3 |
| Fold 4 | Grupos 1, 2, 3 y 5 | Grupo 4 |
| Fold 5 | Grupos 1, 2, 3 y 4 | Grupo 5 |

Las predicciones de los cinco conjuntos de validacion se concatenan para
formar las predicciones **out-of-fold (OOF)**. Asi obtenemos una prediccion
para cada chip de desarrollo sin evaluarlo con un modelo que haya visto su
region.

Esto mide generalizacion geografica. No produce todavia el modelo final de
produccion. Despues de escoger arquitectura e hiperparametros, se entrenara
otro modelo con todas las regiones de desarrollo y se evaluara una sola vez
en las ocho regiones de test reservadas.

## 3. Datos Y Separacion

| Elemento | Valor |
|---|---:|
| Regiones totales | 78 |
| Regiones de desarrollo usadas en CV | 70 |
| Regiones de test excluidas | 8 |
| Chips OOF | 11,429 |
| Chips casi puros, pureza >= 0.98 | 7,545 |
| Chips mixtos, pureza < 0.8 | 2,072 |
| Chips muy mixtos, pureza < 0.6 | 781 |

El test no se uso para entrenar, elegir epoca, ajustar hiperparametros ni
producir estas metricas.

### 3.1 Abundancia Por Clase

La columna "equivalente" suma todas las fracciones de una clase. Por ejemplo,
dos chips con fraccion `0.5` equivalen a un chip completamente cubierto por
esa clase. Es una medida mas informativa que contar solo etiquetas dominantes.

| Clase | Fraccion media | Chips equivalentes | Chips con presencia | Chips >= 0.50 | Chips >= 0.98 |
|---|---:|---:|---:|---:|---:|
| tree | 0.0434 | 495.8 | 1,319 | 439 | 81 |
| low_vegetation | 0.2759 | 3,152.9 | 4,826 | 3,136 | 1,985 |
| crop | 0.1132 | 1,294.2 | 1,932 | 1,340 | 579 |
| barren | 0.0995 | 1,137.5 | 2,095 | 1,121 | 580 |
| water | 0.1422 | 1,625.1 | 2,233 | 1,596 | 1,366 |
| urban | 0.3258 | 3,723.6 | 5,276 | 3,594 | 2,954 |

Lectura:

- `urban` y `low_vegetation` dominan el conjunto.
- `tree` es la clase claramente menos representada.
- `barren` no tiene tan pocos chips puros como `tree`; su mal resultado no se
  explica solo por cantidad.

## 4. Modelo Evaluado

Cada chip tiene tamano `224 x 224` pixeles. DINOv3 lo representa mediante una
rejilla `14 x 14`, es decir, 196 tokens espaciales contextualizados. Cada
token contiene 384 valores.

La misma cabeza MLP se aplica a todos los tokens:

```text
token [384]
  -> LayerNorm
  -> Linear(384, 128)
  -> GELU
  -> Dropout(0.1)
  -> Linear(128, 6)
  -> softmax
  -> distribucion local de 6 clases
```

Para el token `t`, la salida local es:

```text
p_t = softmax(head(z_t))
```

La prediccion del chip es el promedio de las 196 contribuciones:

```text
p_chip = (1 / 196) * sum_t p_t
```

Esto implementa la parte invariante a permutacion de una estructura tipo
Deep Sets. La supervision solo existe a nivel chip: no tenemos una etiqueta
real para cada token. La clasificacion token-level es una variable latente
aprendida porque su promedio debe coincidir con la composicion NLCD.

Consecuencia importante: el acuerdo token es un diagnostico de
individualizacion, no una exactitud token-level contra ground truth.

## 5. Entrenamiento

| Parametro | Valor |
|---|---:|
| Folds | 5 |
| Epocas maximas por fold | 30 |
| Batch size | 64 |
| Hidden dimension | 128 |
| Dropout | 0.1 |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Gradient clipping | 1.0 |
| Scheduler patience | 8 |
| Early stopping | desactivado |
| AMP | activado |
| Parametros entrenables | 50,822 |
| Semillas | 42 a 46 |

La perdida compara la distribucion agregada del chip contra las seis
proporciones objetivo:

```text
loss = 0.7 * Jensen-Shannon + 0.3 * RMSE
```

La mejor epoca de cada fold se selecciona por MAE de validacion. Aunque se
ejecutan 30 epocas, el checkpoint conservado puede proceder de una epoca
anterior. Esto no es early stopping: el entrenamiento completa las 30
epocas y despues usa el mejor checkpoint observado.

## 6. Como Leer Las Metricas

### MAE

Es el error absoluto medio entre fraccion real y predicha. Un MAE `0.064`
significa un error promedio de 6.4 puntos porcentuales por clase.

Es la metrica principal porque conserva una interpretacion directa. No dice,
sin embargo, si el error viene de pocos fallos graves o de muchos fallos
moderados.

### RMSE

Eleva los errores al cuadrado antes de promediarlos. Crece mas que el MAE
cuando existen errores grandes. Si RMSE es mucho mayor que MAE, hay casos
catastroficos aunque el promedio parezca aceptable.

### Pearson `r`

Mide si prediccion y realidad suben y bajan juntas:

- `1`: relacion lineal perfecta.
- `0`: sin relacion lineal.
- `-1`: relacion inversa.

Pearson no mide calibracion. Puede ser alto si muchos ejemplos estan cerca de
0 y 1, aunque las predicciones intermedias sean incorrectas. Por eso siempre
se muestra junto con MAE, RMSE, sesgo y la grafica de dispersion.

### Sesgo

Es `media(prediccion - realidad)`:

- Positivo: el modelo sobreestima la clase.
- Negativo: el modelo la subestima.
- Cercano a cero: no implica que cada chip sea correcto; errores positivos y
  negativos pueden cancelarse.

### Accuracy Dominante

Compara solamente la clase de mayor fraccion. Es util para clasificacion
gruesa, pero ignora la calidad de las otras cinco proporciones.

### Acuerdo Token En Chips Puros

En un chip cuya clase real ocupa al menos `0.98`, mide que fraccion de los 196
tokens tiene esa clase como `argmax`. Si el chip es puro pero el acuerdo es
`0.52`, aproximadamente la mitad de sus tokens fueron asignados a otras
clases.

## 7. Robustez Entre Folds

| Metrica | Media +/- desviacion | Min | Max |
|---|---:|---:|---:|---:|
| MAE agregado | 0.0641 +/- 0.0140 | 0.0429 | 0.0808 |
| MAE chips con pureza >= 0.8 | 0.0536 +/- 0.0128 | 0.0362 | 0.0682 |
| MAE chips mixtos | 0.1100 +/- 0.0171 | 0.0831 | 0.1279 |
| MAE del histograma duro de tokens | 0.0633 +/- 0.0159 | 0.0379 | 0.0810 |
| Acuerdo token en chips >= 0.98 | 0.8846 +/- 0.0402 | 0.8408 | 0.9330 |

![Metricas por fold](figures/e2_token_groupkfold_v1/cv_fold_metrics.png)

La diferencia `0.0429-0.0808` entre el mejor y el peor fold es demasiado
grande para confiar en un solo split. Los resultados dependen de la
geografia no vista.

![MAE por clase y fold](figures/e2_token_groupkfold_v1/cv_per_class_mae.png)

Cada punto representa el MAE obtenido por una clase en uno de los cinco
folds. La dispersion vertical muestra cuanto depende esa clase de la
geografia usada como validacion.

| Fold | Chips | Mejor epoca | MAE | MAE puro | MAE mixto | Acuerdo token puro |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,188 | 17 | 0.0600 | 0.0452 | 0.1127 | 0.9201 |
| 2 | 2,231 | 24 | 0.0671 | 0.0598 | 0.1062 | 0.8408 |
| 3 | 2,448 | 7 | 0.0808 | 0.0682 | 0.1279 | 0.8732 |
| 4 | 2,292 | 18 | 0.0696 | 0.0588 | 0.1202 | 0.8561 |
| 5 | 2,270 | 29 | 0.0429 | 0.0362 | 0.0831 | 0.9330 |

Las mejores epocas van de `7` a `29`. No hay evidencia para imponer un
early stopping agresivo de cinco epocas en los siguientes experimentos.

## 8. Dispersion Real Contra Predicha

![MAE y RMSE OOF por clase](figures/e2_token_groupkfold_v1/oof_per_class.png)

Esta primera comparacion resume la magnitud del error por clase. La dispersion
que sigue permite ver de donde proviene ese error y si ocurre cerca de 0, en
mezclas intermedias o en chips puros.

![Dispersion OOF por clase](figures/e2_token_groupkfold_v1/oof_scatter.png)

Como leer cada panel:

- Eje X: fraccion real de la clase.
- Eje Y: fraccion predicha.
- Diagonal punteada: prediccion perfecta.
- Hexagonos oscuros: muchas muestras en esa zona.
- Debajo de la diagonal: subestimacion.
- Encima de la diagonal: sobreestimacion.
- Columnas en `x=0` y `x=1`: abundancia de ausencias y chips puros.

Esta grafica responde a la duda sobre Pearson. Una nube con muchos puntos en
los extremos puede conservar buena correlacion global, aunque el modelo falle
al estimar valores intermedios o convierta chips puros en mezclas.

| Clase | MAE | RMSE | Pearson | Sesgo | Lectura principal |
|---|---:|---:|---:|---:|---|
| tree | 0.0396 | 0.1364 | 0.6444 | +0.0045 | MAE global pequeno por muchas ausencias, pero falla en presencia alta |
| low_vegetation | 0.1527 | 0.2953 | 0.7178 | -0.0020 | Sigue la tendencia, pero con gran dispersion y errores grandes |
| crop | 0.0490 | 0.1466 | 0.8664 | +0.0053 | Buena tendencia; comprime predicciones altas |
| barren | 0.0931 | 0.2370 | 0.5569 | -0.0094 | Separacion debil y fuerte confusion en chips puros |
| water | 0.0174 | 0.0849 | 0.9678 | +0.0010 | Mejor clase; nube cercana a la diagonal |
| urban | 0.0343 | 0.0909 | 0.9786 | +0.0004 | Correlacion y calibracion muy buenas |

### Interpretacion Por Clase

**tree**

El MAE `0.0396` parece bueno, pero la clase solo ocupa en promedio `0.0434`
del dataset. Los muchos chips con `tree=0` reducen el MAE. Cuando la fraccion
real es alta, la prediccion suele quedarse muy por debajo. Pearson `0.6444`
y RMSE `0.1364` muestran que los casos positivos siguen siendo dificiles.

**low_vegetation**

Tiene el mayor MAE: `0.1527`. El sesgo global es casi cero, pero esto ocurre
porque sobreestimaciones y subestimaciones se cancelan. La nube amplia y el
RMSE `0.2953` indican errores grandes a nivel chip.

**crop**

Pearson `0.8664` muestra buena ordenacion. Sin embargo, la calibracion en
fracciones altas se aplana: objetivos cercanos a 1 suelen recibir alrededor
de 0.8. El modelo reconoce la clase, pero mezcla parte de ella con otras.

**barren**

Es la clase mas preocupante. Pearson `0.5569`, RMSE `0.2370` y la dispersion
en todo el plano muestran que una sola etiqueta agrupa dominios visualmente
muy distintos: dunas, minas, salares, roca y desierto. La cantidad de chips
puros no es minima, por lo que agregar solamente mas ejemplos iguales no
garantiza resolverlo.

**water**

Es la clase mas estable. MAE `0.0174`, Pearson `0.9678` y calibracion cercana
a la diagonal indican que sus tokens son espectral y visualmente
distinguibles en la mayor parte de las regiones.

**urban**

Pearson `0.9786` y sesgo casi nulo muestran generalizacion fuerte. Los chips
urbanos puros tambien presentan el mejor acuerdo token.

## 9. Calibracion

![Calibracion OOF](figures/e2_token_groupkfold_v1/oof_calibration.png)

Cada punto agrupa chips con fracciones reales parecidas. El tamano representa
abundancia.

- `water` y `urban` permanecen cerca de la diagonal.
- `tree` subestima de forma progresiva las fracciones altas.
- `crop` subestima los intervalos mas puros.
- `low_vegetation` sobreestima fracciones pequenas y subestima fracciones
  grandes: comprime la distribucion hacia valores medios.
- `barren` sobreestima presencia baja y subestima severamente presencia alta.

Esta figura es mas apropiada que Pearson para responder si `0.8` real se
predice aproximadamente como `0.8`.

## 10. Pureza Y Mezclas

![Error segun pureza](figures/e2_token_groupkfold_v1/oof_pure_mixed.png)

| Grupo | Chips | MAE |
|---|---:|---:|
| Todos | 11,429 | 0.0643 |
| Pureza >= 0.8 | 9,357 | 0.0538 |
| Pureza < 0.8 | 2,072 | 0.1122 |
| Pureza < 0.6 | 781 | 0.1156 |

El MAE casi se duplica en chips mixtos. El resultado global esta favorecido
por la gran cantidad de ejemplos casi puros. Los proximos experimentos deben
reportar siempre ambos grupos por separado.

## 11. Individualizacion En Chips Casi Puros

Se consideran casi puros los chips cuya fraccion real maxima es al menos
`0.98`.

| Clase real | Chips | Probabilidad agregada correcta | Acuerdo token | Fallos con acuerdo < 0.8 |
|---|---:|---:|---:|---:|
| tree | 81 | 0.570 | 0.635 | 54.3% |
| low_vegetation | 1,985 | 0.761 | 0.789 | 27.1% |
| crop | 579 | 0.817 | 0.841 | 20.2% |
| barren | 580 | 0.505 | 0.521 | 58.1% |
| water | 1,366 | 0.965 | 0.977 | 3.0% |
| urban | 2,954 | 0.988 | 0.992 | 1.5% |

![Comportamiento en chips casi puros](figures/e2_token_groupkfold_v1/cv_pure_chip_behavior.png)

La figura contiene tres diagnosticos:

1. Probabilidad agregada asignada a la clase pura real.
2. Fraccion de tokens cuyo `argmax` coincide con esa clase.
3. Porcentaje de chips donde menos de 80% de tokens coincide.

`barren` confirma el problema original: aunque el chip sea casi puro, la
salida promedio correcta es solo `0.505` y el acuerdo token `0.521`. No es
solo incertidumbre en bordes mixtos.

En `tree`, la evidencia es mas debil porque solo existen 81 chips puros y 41
proceden de una misma region. Aqui la falta de diversidad geografica es una
explicacion plausible.

## 12. Variacion Por Region

![MAE por region](figures/e2_token_groupkfold_v1/oof_region_mae.png)

Las regiones con mayor MAE por chip fueron:

| Region | MAE chip | MAE composicion media | Chips |
|---|---:|---:|---:|
| vegetation_georgia_forest | 0.2592 | 0.2374 | 172 |
| soil_hibbing_mine_mn | 0.2584 | 0.2467 | 140 |
| soil_great_sand_dunes_co | 0.2157 | 0.2150 | 154 |
| soil_bingham_mine_ut | 0.2097 | 0.1972 | 165 |
| soil_bonneville_ut | 0.1815 | 0.1589 | 153 |
| soil_white_sands_nm | 0.1790 | 0.1710 | 180 |
| water_sacramento_delta_ca | 0.1764 | 0.1713 | 165 |

La lista apunta a dos frentes:

- `barren` cambia mucho entre subdominios de suelo y mineria.
- Algunas regiones vegetales mezclan `tree`, `low_vegetation` y `crop` de una
  forma que el modelo no transfiere bien.

## 13. Que Podemos Concluir

1. El problema observado no era solo un split malo. Aparece en varios folds.
2. El modelo aprende señales locales utiles: `water` y `urban` alcanzan alto
   acuerdo token sin supervision token-level.
3. La agregacion por promedio funciona como restriccion weakly supervised,
   pero no obliga a una unica descomposicion local.
4. `tree` necesita mas regiones con cobertura pura e independiente.
5. `barren` necesita revisar taxonomia y diversidad, no solo aumentar volumen.
6. Los chips mixtos son el principal reto para el objetivo de desmezcla.

## 14. Que No Podemos Concluir

- El acuerdo token no es exactitud espacial real porque no existen etiquetas
  token-level.
- Pearson alto no demuestra buena calibracion.
- Las cinco redes no deben promediarse automaticamente como modelo final.
- No se ha medido todavia el desempeño en las ocho regiones de test.
- No se ha demostrado que cada token corresponda a un pixel individual. Cada
  token resume un parche de `16 x 16` pixeles y ya contiene contexto global
  introducido por self-attention.

## 15. Criterio Para Los Siguientes Experimentos

Mantener exactamente los mismos folds y comparar:

1. MAE medio y desviacion entre folds.
2. MAE OOF por clase.
3. MAE en chips mixtos.
4. Acuerdo token y fallos en chips puros por clase.
5. Calibracion real contra predicha.
6. Variacion por region.

Un experimento nuevo solo se considera mejor si reduce el error global sin
degradar `tree`, `barren` o los chips mixtos. La desviacion entre folds debe
reportarse junto con la media.

## 16. Reproduccion

Desde la raiz `HACK-Spectral-Unmixing`:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_groupkfold_v1 `
  --folds 5 `
  --epochs 30 `
  --batch-size 64 `
  --device cuda
```

Para regenerar metricas y graficas usando folds ya terminados:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_groupkfold_v1 `
  --folds 5 `
  --epochs 30 `
  --batch-size 64 `
  --device cuda `
  --resume
```

## 17. Artefactos

```text
outputs/e2/cross_validation/e2_6class_token_groupkfold_v1/
  metadata.json
  folds.json
  report.md
  fold_configs/
  folds/
    fold_01/
    fold_02/
    fold_03/
    fold_04/
    fold_05/
  metrics/
    oof.json
    pure_chip_behavior.json
  predictions/
    oof.npz
  figures/
    cv_fold_metrics.png
    cv_per_class_mae.png
    cv_pure_chip_behavior.png
    oof_per_class.png
    oof_scatter.png
    oof_calibration.png
    oof_pure_mixed.png
    oof_region_mae.png
```

El `report.md` dentro del directorio del experimento es generado
automaticamente. Este documento es el registro interpretativo permanente que
explica por que se ejecuto el experimento y como deben leerse sus resultados.
