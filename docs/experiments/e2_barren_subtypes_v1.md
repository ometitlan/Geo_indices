# E2 Barren Subtypes V1

**Estado:** completado; la division plana no resuelve barren puro
**Taxonomia:** `e2_8class_barren3`
**Calidad de etiqueta:** anotacion regional debil sobre NLCD 31

## Objetivo

La clase `barren` fue el fallo estructural mas fuerte del modelo de seis
clases. En chips con al menos `0.98` de barren, la probabilidad correcta media
fue `0.505` y el acuerdo token fue `0.521`.

NLCD representa todas estas superficies con un unico codigo, `31 Barren
Land`, aunque visual y fisicamente incluye minas, dunas, roca, salares y
playas. Este experimento reemplaza `barren` por tres subclases:

1. `barren_natural`: arena, roca, desierto y abanicos aluviales.
2. `barren_saline`: salares, playas, yeso y otras evaporitas.
3. `barren_mining`: minas, relaves y superficies extractivas.

La taxonomia completa queda:

```text
tree
low_vegetation
crop
barren_natural
barren_saline
barren_mining
water
urban
```

## Por Que No Se Uso Clustering Como Etiqueta

Se probaron agrupamientos K-means de los 782 chips con `barren >= 0.98`
utilizando features DINOv3 estandarizados y reducidos a 50 componentes PCA.

| Grupos | Silhouette |
|---:|---:|
| 2 | 0.0527 |
| 3 | -0.0068 |
| 4 | -0.0098 |
| 5 | 0.0058 |
| 6 | 0.0174 |

Un silhouette cercano a cero significa que no existen grupos compactos y
claramente separados. K-means distinguio parcialmente superficies muy claras,
pero no produjo categorias fisicas estables. Usar esos clusters como etiquetas
habria convertido una particion arbitraria del espacio DINOv3 en supuesto
ground truth.

## Fuente De Supervision

La cantidad total de barren sigue procediendo de NLCD 31. El subtipo se
asigna segun el AOI, que cubre una region pequena seleccionada alrededor de
un landform conocido.

### Salino

```text
soil_alvord_desert_or
soil_black_rock_nv
soil_bonneville_ut
soil_soda_lake_ca
soil_trona_pinnacles_ca
soil_white_sands_nm
water_great_salt_lake_ut
water_salton_sea_ca
```

### Minero

```text
soil_bingham_mine_ut
soil_grants_mine_nm
soil_hibbing_mine_mn
soil_kennecott_tailings_ut
soil_morenci_mine_az
soil_powder_river_mine_wy
soil_sierrita_mine_az
```

### Natural

El resto de los pixeles NLCD 31 se asigna a `barren_natural`. Esto incluye
dunas, desiertos, roca expuesta y arena costera.

Esta regla es reproducible, pero sigue siendo una etiqueta debil. No implica
que cada pixel NLCD 31 dentro de una region minera sea material minero puro.

## Auditoria Visual

![Montaje de subclases barren](figures/e2_barren_subtypes_v1/barren_subtypes_montage.png)

Cada imagen es el chip con mayor fraccion del subtipo en una de las regiones
con mayor soporte. El montaje permite detectar asignaciones regionales
visualmente incoherentes antes del entrenamiento.

## Soporte

### Dataset Completo

| Clase | Chips equivalentes | Presencia | Fraccion >= 0.50 | Fraccion >= 0.98 |
|---|---:|---:|---:|---:|
| barren_natural | 500.4 | 1,193 | 467 | 239 |
| barren_saline | 543.5 | 749 | 544 | 362 |
| barren_mining | 350.9 | 501 | 371 | 181 |

### Regiones De Desarrollo

| Clase | Chips equivalentes | Presencia | Fraccion >= 0.50 | Fraccion >= 0.98 |
|---|---:|---:|---:|---:|
| barren_natural | 498.7 | 1,162 | 467 | 239 |
| barren_saline | 383.5 | 589 | 384 | 202 |
| barren_mining | 255.3 | 344 | 270 | 139 |

Hay soporte suficiente para una primera cross-validation. `barren_mining` es
la subclase menos abundante y debe vigilarse por fold.

### Test Reservado

| Clase | Chips equivalentes | Fraccion >= 0.50 | Fraccion >= 0.98 |
|---|---:|---:|---:|
| barren_natural | 1.7 | 0 | 0 |
| barren_saline | 160.0 | 160 | 160 |
| barren_mining | 95.7 | 101 | 42 |

El test actual no evalua `barren_natural` dominante. Por tanto:

- La comparacion principal sera Group K-Fold geografico.
- No se afirmara rendimiento completo de las tres subclases usando ese test.
- Se debe exportar posteriormente un AOI nuevo de barren natural reservado.

## Datos Y Cache

```text
data/processed/e2/chips_e2_8class_barren3.jsonl
data/processed/e2/features/e2_8class_barren3_dinov3_vits14_tokens/
```

El manifest contiene los mismos 12,760 chips que la taxonomia anterior. Los
tokens DINOv3 no se recalcularon: se valido que `sample_id`, region, imagen,
fila, columna y tamano coincidieran en todas las filas, y se creo un hardlink
al mismo `tokens.npy`.

## Entrenamientos

```text
outputs/e2/cross_validation/e2_8class_barren3_token_groupkfold_v1/
outputs/e2/cross_validation/e2_8class_barren3_token_groupkfold_matched_v1/
```

El primer directorio fue un piloto cuyos folds se balancearon de nuevo para
las ocho clases. Dio una senal favorable, pero no permitia atribuir la mejora
a la taxonomia porque las regiones de validacion cambiaron.

El segundo es el experimento definitivo. Reutiliza exactamente las regiones
de cada fold del baseline de seis clases. Por tanto, cada prediccion OOF del
baseline y del candidato corresponde al mismo chip y a la misma region de
validacion.

| Fold | Regiones | Chips | Mejor epoca | MAE 8 clases |
|---:|---:|---:|---:|---:|
| 1 | 14 | 2,188 | 19 | 0.0452 |
| 2 | 13 | 2,231 | 7 | 0.0554 |
| 3 | 15 | 2,448 | 7 | 0.0641 |
| 4 | 14 | 2,292 | 19 | 0.0543 |
| 5 | 14 | 2,270 | 43 | 0.0323 |

Se entrenaron las 50 epocas completas sin early stopping y se conservo el
checkpoint con menor MAE de validacion. Los mejores checkpoints en 19 y 43
confirman que limitar todos los folds a cinco epocas habria sido incorrecto.

## Comparacion Justa A Seis Clases

Para comparar con el baseline se reconstruyo la salida original:

```text
barren_total = barren_natural + barren_saline + barren_mining
```

![Comparacion de metricas](figures/e2_barren_subtypes_v1/metric_comparison.png)

Las barras verdes son el modelo de ocho clases despues de volver a sumar los
tres tipos de barren. La pequena reduccion de MAE global no implica que
`barren` haya quedado mejor identificado: su correlacion disminuye.

| Metrica OOF | Baseline 6 clases | Barren dividido y colapsado | Cambio |
|---|---:|---:|---:|
| MAE global | 0.06435 | 0.06316 | -0.00119 |
| RMSE global | 0.18209 | 0.17968 | -0.00241 |
| Accuracy dominante | 0.81311 | 0.81503 | +0.00192 |
| Pearson macro | 0.78865 | 0.79143 | +0.00278 |
| MAE barren | 0.09313 | 0.09120 | -0.00193 |
| Pearson barren | 0.55685 | 0.52501 | -0.03184 |
| Sesgo barren | -0.00936 | -0.02808 | -0.01872 |

La reduccion de MAE de barren es de aproximadamente 2%, pero viene acompanada
de menor Pearson y una subestimacion tres veces mayor. No es una mejora
robusta de la clase.

## Dispersion De Barren

![Dispersion barren](figures/e2_barren_subtypes_v1/barren_scatter_comparison.png)

Cada hexagono agrupa chips con fracciones reales y predichas parecidas. La
diagonal es la prediccion perfecta. El panel derecho conserva muchos chips
reales cercanos a uno con predicciones bajas; dividir la etiqueta no acerca
esa poblacion a la diagonal.

## El Caso Primordial: Chips Barren Puros

![Comparacion en barren puro](figures/e2_barren_subtypes_v1/pure_barren_comparison.png)

Las dos primeras barras deben subir y las dos barras de fallo deben bajar. En
este experimento sucede lo contrario.

| Metrica en 580 chips con barren >= 0.98 | Baseline | Dividido y colapsado |
|---|---:|---:|
| Fraccion barren total predicha | 0.5053 | 0.4059 |
| MAE barren | 0.4939 | 0.5932 |
| Acuerdo token barren | 0.5212 | 0.4046 |
| Bags con barren predicho < 0.8 | 72.59% | 83.79% |
| Chips con acuerdo token < 0.8 | 58.10% | 71.38% |

Esta es la razon principal para no adoptar la cabeza plana de ocho clases.
Aunque el promedio global cambia poco, empeora precisamente el caso que
motivaba el experimento.

## Que Aprendio Sobre Los Subtipos

![Comportamiento por subtipo](figures/e2_barren_subtypes_v1/barren_subtype_pure_behavior.png)

| Subtipo puro >= 0.98 | Chips | Fraccion correcta predicha | Acuerdo token | Fallo token < 0.8 |
|---|---:|---:|---:|---:|
| barren_natural | 239 | 0.3197 | 0.3345 | 79.92% |
| barren_saline | 202 | 0.3308 | 0.3367 | 70.30% |
| barren_mining | 139 | 0.1742 | 0.1486 | 93.53% |

`barren_mining` es especialmente debil. La etiqueta regional asigna todo
NLCD 31 del AOI minero al subtipo mining, aunque visualmente puede incluir
roca natural, caminos, suelo y relaves. Al mismo tiempo es la subclase con
menos soporte. Esa combinacion produce supervision ruidosa y fragmentada.

## Conclusion

La hipotesis fisica era razonable: NLCD 31 agrupa materiales distintos. Sin
embargo, convertirlos directamente en tres salidas competidoras no resolvio
el problema. El experimento indica:

1. La taxonomia de ocho clases no debe reemplazar todavia al baseline.
2. El problema de barren puro no es solamente que NLCD 31 mezcle materiales.
3. Falta diversidad geografica y la etiqueta regional de subtipo es demasiado
   debil para entrenar una clasificacion plana.
4. La perdida agregada permite satisfacer parcialmente la composicion
   repartiendo probabilidad entre tokens y clases incorrectas.
5. Los folds emparejados son obligatorios para futuras ablaciones; el piloto
   con folds nuevos produjo una conclusion demasiado optimista.

## Siguiente Experimento

El siguiente paso debe atacar primero la individualizacion de la clase amplia
`barren`, sin fragmentarla:

1. Volver a la cabeza de seis clases.
2. Mantener la perdida agregada de proporciones.
3. Para chips con pureza >= 0.98, agregar una perdida auxiliar token-level que
   empuje cada token hacia la clase dominante.
4. Construir bags sinteticos mezclando tokens de chips puros de regiones
   distintas en proporciones conocidas.
5. Evaluar con los mismos cinco folds y observar especialmente los 580 chips
   barren puros.

La mezcla artificial propuesta es pertinente, pero conviene hacerla sobre
bags de tokens puros. Asi se conoce exactamente la proporcion objetivo y se
prueba la propiedad aditiva del agregador sin introducir bordes artificiales
en las imagenes.

Los subtipos pueden retomarse despues con una arquitectura jerarquica:
primero `barren` contra las otras cinco clases y, condicionado a barren, una
cabeza secundaria `natural/saline/mining`. Esto evita que los subtipos
compitan con agua, vegetacion y urbano en la misma normalizacion.

## Reproduccion

Entrenamiento controlado:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_8class_barren3_token_groupkfold_matched_v1 `
  --manifest data\processed\e2\chips_e2_8class_barren3.jsonl `
  --token-dir data\processed\e2\features\e2_8class_barren3_dinov3_vits14_tokens `
  --reference-split configs\e2\e2_8class_barren3_reference_split.json `
  --folds-from outputs\e2\cross_validation\e2_6class_token_groupkfold_v1\folds.json `
  --epochs 50 `
  --batch-size 64 `
  --device cuda `
  --resume
```

Comparacion colapsada:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\compare_e2_barren3_oof.py
```

Los numeros completos estan en:

```text
outputs/e2/cross_validation/e2_8class_barren3_token_groupkfold_matched_v1/
outputs/e2/cross_validation/e2_8class_barren3_token_groupkfold_matched_v1/comparison_6class/
```
