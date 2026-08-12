# E2: analisis visual de features y modelos iniciales

## Resumen rapido

Trabajamos con:

- 12,760 chips NAIP.
- 78 regiones independientes.
- 6 proporciones objetivo: arboles, vegetacion baja, cultivo, suelo desnudo,
  agua y urbano.
- 1,536 features DINOv3 por chip.

Los resultados principales son:

- Los features contienen informacion real: reducen el error aproximadamente a
  la mitad frente a responder siempre con el promedio.
- Urbano y agua son las clases mas faciles.
- Vegetacion baja y suelo desnudo son las clases mas confusas.
- La MLP funciona mejor en chips casi puros.
- LinearSVR es mas estable cuando varias clases aparecen mezcladas.
- Test confirma el rendimiento general, pero ya debe considerarse un holdout
  exploratorio consumido.

## Division geografica

![Division geografica](figures/e2_feature_baselines_validation/geographic_split_overview.png)

**Como leerla:** train contiene 62 regiones para aprender. Validation y test
contienen 8 regiones diferentes cada uno. Ninguna region se repite entre
conjuntos.

Esto es mas exigente que dividir chips al azar. El modelo debe funcionar en
lugares nuevos y no puede obtener una buena nota memorizando una region.

## Cuantos datos hay por clase

![Abundancia por clase](figures/e2_feature_baselines_validation/class_abundance.png)

**Panel izquierdo:** de cada 100 unidades de area supervisada, aproximadamente
33 son urbanas, 26 son vegetacion baja, 15 son agua, 11 cultivo, 11 suelo
desnudo y 5 arboles.

**Panel derecho:** compara chips donde una clase es dominante con chips casi
puros. Arboles es la clase con menos ejemplos. Por eso una metrica global puede
verse bien aunque el modelo todavia falle en esta clase.

## Tenemos chips puros o mezclados

![Pureza de los chips](figures/e2_feature_baselines_validation/purity_by_split.png)

Alrededor de 82% de los chips estan dominados en al menos 80% por una sola
clase. Solo 18% son mezclados.

Esto explica por que reconocer la clase dominante puede funcionar bien antes
que el unmixing. Para mejorar proporciones necesitamos mas regiones de
transicion, no solamente mas ventanas vecinas de zonas casi puras.

## Composicion de cada conjunto

![Composicion por split](figures/e2_feature_baselines_validation/split_composition.png)

Cada barra suma 100%. Validation y test no tienen exactamente la misma
composicion que train porque representan regiones nuevas.

Por ejemplo, validation contiene proporcionalmente mas agua y suelo desnudo,
y menos vegetacion baja. Esta diferencia hace que sus resultados sean una
prueba real de transferencia geografica.

## Los features separan las clases

![PCA de features](figures/e2_feature_baselines_validation/feature_pca_dominant.png)

Cada punto representa un chip. Puntos cercanos tienen features DINOv3
parecidos. Los colores muestran la clase dominante.

La separacion no es perfecta porque la imagen solo muestra dos direcciones de
128 componentes PCA. Aun asi, permite observar grupos y superposiciones. La
mezcla entre vegetacion baja, cultivo y suelo desnudo anticipa las confusiones
de los modelos.

## Clasificacion dominante con SVM

![Matriz de confusion SVM](figures/e2_feature_baselines_validation/linear_svc_confusion_validation.png)

Las filas son la clase real y las columnas la prediccion. La diagonal representa
aciertos:

- Urbano: 100% de recall en estas regiones de validation.
- Cultivo: 99%.
- Agua: 90%.
- Arboles: 56%.
- Suelo desnudo: 42%.
- Vegetacion baja: 39%.

Vegetacion baja se confunde principalmente con cultivo y suelo desnudo. La
balanced accuracy general es `0.709`.

## Comparacion general de proporciones

![Comparacion general](figures/e2_feature_baselines_validation/model_overall_comparison.png)

En MAE una barra corta es mejor. En Pearson una barra larga es mejor.

- Promedio constante: MAE `0.250`.
- LinearSVR: MAE `0.126`, Pearson `0.777`.
- MLP: MAE `0.121`, Pearson `0.766`.

Ambos modelos usan informacion visual real. La MLP gana ligeramente en error
medio, mientras LinearSVR sigue un poco mejor las variaciones.

Un MAE de `0.12` puede interpretarse aproximadamente como 12 puntos
porcentuales de error por clase.

## Validation frente a test

![Validation frente a test](figures/e2_feature_baselines_validation/validation_vs_test_models.png)

Los mismos modelos, entrenados exclusivamente con train, se evaluaron sobre
validation y test:

```text
modelo       validation MAE   test MAE   validation Pearson   test Pearson
LinearSVR        0.126         0.130           0.777              0.760
MLP              0.121         0.116           0.766              0.784
```

No existe una caida general al pasar a test. La MLP incluso mejora ligeramente.
Esto indica que el resultado no dependia exclusivamente de las ocho regiones de
validation.

El test actual ya se habia observado en el piloto anterior. Por tanto sirve para
diagnostico y comparacion, pero una afirmacion final necesitara nuevas regiones
que todavia no hayamos inspeccionado.

## Resultado por clase

![Comparacion por clase](figures/e2_feature_baselines_validation/model_per_class_comparison.png)

El panel izquierdo muestra error; el derecho muestra correlacion:

- Urbano es la clase mas estable.
- Agua tiene correlacion alta, pero suele ser subestimada.
- Cultivo presenta un resultado intermedio razonable.
- Suelo desnudo tiene el mayor error.
- Vegetacion baja mantiene una correlacion limitada.
- Arboles tiene pocos ejemplos y cambia bastante entre regiones.

La siguiente mejora no debe optimizar solo el promedio general. Debe atacar
suelo desnudo, vegetacion baja y las mezclas entre ambas.

## Resultado de test por clase

![Test por clase](figures/e2_feature_baselines_validation/test_model_per_class.png)

En test, la MLP obtiene:

```text
clase              MAE     Pearson
tree              0.062      0.920
low_vegetation    0.159      0.377
crop              0.102      0.780
barren            0.140      0.789
water             0.153      0.678
urban             0.077      0.961
```

`low_vegetation` continua siendo la clase mas debil. `water` conserva una
correlacion moderada, pero tiene un error alto y sesgo negativo: reconoce donde
hay mas agua, pero suele predecir menos agua de la existente.

## Chips puros frente a mezclados

![Puros frente a mezclados](figures/e2_feature_baselines_validation/pure_vs_mixed_comparison.png)

Esta es la comparacion mas importante para unmixing:

- En chips puros, la MLP obtiene menor error.
- En chips mezclados, LinearSVR conserva mejor correlacion y menor error.
- La MLP pierde estabilidad cuando varias clases comparten el chip.

Por ahora LinearSVR es el baseline mas prudente para estudiar mezclas, aunque la
MLP tenga el mejor MAE global.

## Puros y mezclados en test

![Puros y mezclados en test](figures/e2_feature_baselines_validation/test_pure_vs_mixed.png)

La MLP obtiene MAE `0.114` sobre 1,105 chips puros y `0.123` sobre 226 chips
mezclados. Su Pearson baja de `0.800` a `0.639`.

LinearSVR presenta MAE `0.132` en puros y `0.120` en mezclados, con Pearson que
baja de `0.769` a `0.670`.

La lectura es:

- La MLP estima mejor los extremos puros.
- LinearSVR mantiene algo mejor el orden relativo en las mezclas.
- Ninguno resuelve todavia de forma convincente las composiciones intermedias.

## Real frente a predicho

![Real frente a predicho](figures/e2_feature_baselines_validation/mlp_validation_scatter.png)

Cada punto es un chip. La diagonal punteada representa una prediccion perfecta.

- Puntos debajo de la diagonal: el modelo subestima.
- Puntos encima: el modelo sobreestima.
- Una nube estrecha alrededor de la diagonal indica buen comportamiento.

Urbano sigue bien la diagonal. Agua muestra subestimacion. Suelo desnudo y
vegetacion baja presentan mucha dispersion.

## Real frente a predicho en test

![Real frente a predicho en test](figures/e2_feature_baselines_validation/mlp_test_scatter.png)

Esta figura confirma que Pearson no mide calibracion:

- `tree` alcanza `r=0.92`, pero muchos chips con valor real `1.0` se predicen
  entre aproximadamente `0.5` y `0.9`.
- `water` alcanza `r=0.68`, pero muchos chips puros quedan lejos de `1.0`.
- `barren` alcanza `r=0.79`, aunque varias predicciones puras quedan alrededor
  de `0.3` a `0.8`.
- `urban` es la clase que mejor sigue la diagonal.

Los objetivos se concentran cerca de `0` y `1`. Separar correctamente esos dos
grupos puede producir Pearson alto aunque los valores predichos esten lejos del
valor real. Por eso siempre debemos leer juntos Pearson, MAE, sesgo y distancia
a la diagonal.

## Resultado por region nueva

![Error por region](figures/e2_feature_baselines_validation/validation_region_mae.png)

Una barra corta significa que la composicion promedio regional se recupero bien.

Boston y Salt Lake City son relativamente faciles. Bingham Mine y Great Salt
Lake son mas dificiles, en concordancia con los problemas de suelo desnudo y
mezclas entre agua y suelo.

## Regiones de test

![Error por region de test](figures/e2_feature_baselines_validation/test_region_mae.png)

San Francisco, Las Vegas y Kansas cropland transfieren bien. Florida Keys es la
region mas dificil: los modelos apenas mejoran el promedio constante. Black Rock
Desert y Morenci Mine tambien mantienen errores relevantes.

Este resultado muestra por que no basta una metrica global. Algunas geografias
funcionan bien mientras otras siguen fuera de distribucion.

## Conclusion

Los features DINOv3 son suficientemente informativos para continuar con
experimentos rapidos. No obstante, el dataset esta dominado por chips puros y
las clases no estan equilibradas.

El siguiente barrido debe realizarse solo con validation:

1. Comparar PCA de 64, 128 y 256 componentes.
2. Ajustar regularizacion y epsilon de LinearSVR.
3. Ajustar ancho y regularizacion de la MLP.
4. Reportar siempre resultados separados para chips puros y mezclados.
5. Usar validation para elegir configuraciones.
6. Tratar el test actual como diagnostico ya consumido.
7. Crear un nuevo holdout geografico antes de emitir una conclusion final.

El notebook ejecutable es
[`01_e2_feature_analysis_baselines.ipynb`](../../notebooks/01_e2_feature_analysis_baselines.ipynb).
