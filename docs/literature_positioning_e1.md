# Literature Positioning E1

Notas de lectura para ubicar el experimento E1 frente a trabajos cercanos.

## Paper 1: On-orbit model training for satellite imagery with label proportions

Referencia consultada localmente: `On-orbit model training for satellite imagery with.pdf`

Referencia: Raul Ramos-Pollan y Fabio A. Gonzalez, arXiv:2306.12461v2, 2023.
Codigo reportado por los autores: https://github.com/rramosp/llpeo

### Pregunta del paper

Quieren entrenar modelos ligeros para imagenes satelitales cuando solo existen proporciones agregadas por unidades administrativas, no etiquetas por chip o pixel.

El caso central es Learning from Label Proportions (LLP):

```text
chips de imagen -> prediccion por chip
pero la supervision disponible -> proporciones por comuna/municipio
```

### Datos

- Imagen de entrada: Sentinel-2 RGB, 10 m.
- Chip: 100 x 100 pixeles, aproximadamente 1 km2.
- Etiquetas fuente:
  - ESA WorldCover 2020, 10 m.
  - GHSL population density, 250 m.
- Regiones:
  - Benelux, 72,213 km2.
  - Colombia NE, 69,193 km2.
- Para entrenar usan proporciones agregadas por comuna.
- Para evaluar si tienen etiquetas finas derivadas de WorldCover/GHSL, pero solo las usan como metrica.

### Modelos evaluados

El resultado mas importante para nosotros es que modelos muy pequenos compiten o ganan contra modelos mas grandes.

Modelos:

- `downconv`: dos convoluciones simples, 5,189 parametros.
- `qkm`: probabilistic kernel mixtures, 3,457 parametros.
- `vgg16unet`: 23.7M parametros.
- `customunet`: 482K parametros.

Entrenan 50 epocas. Seleccionan el mejor checkpoint con validation loss.

### Metricas

- MAE de proporciones a nivel chip.
- F1 pixel-level para la salida tipo segmentacion.

Para esaworldcover reportan:

```text
Benelux:
downconv MAE 0.068, F1 0.636
qkm      MAE 0.068, F1 0.633
vgg16unet MAE 0.085, F1 0.548

Colombia NE:
downconv MAE 0.059, F1 0.808
qkm      MAE 0.053, F1 0.778
vgg16unet MAE 0.074, F1 0.676
```

### Que nos quita

Este paper ya cubre gran parte de la idea general:

```text
prediccion de proporciones por chip
+ supervision debil con proporciones agregadas
+ Earth Observation
+ evaluacion chip-level
+ labels gruesas/coarse
```

Por tanto, nuestro aporte no puede formularse como:

> entrenar land cover con proporciones agregadas

Eso ya esta hecho.

Tambien nos obliga a tomar en serio modelos simples como baseline. Si no comparamos contra una cabeza/convolucion pequena, DINOv3 puede parecer mejor solo porque no lo retamos.

### Que nos deja

Nuestro E1 no es identico. Diferencias potencialmente defendibles:

1. Resolucion y sensor:
   - Ellos: Sentinel-2 RGB a 10 m.
   - Nosotros: NAIP RGB/NIR a 1 m.

2. Etiqueta:
   - Ellos: ESA WorldCover/GHSL.
   - Nosotros: NLCD 30 m sobre NAIP 1 m.

3. Modelo:
   - Ellos: modelos entrenados desde cero, pequenos.
   - Nosotros: foundation model visual congelado + cabeza ligera.

4. Objetivo practico:
   - Ellos: on-orbit, bajo computo y bajo uplink.
   - Nosotros: exploracion de alineamiento NAIP-NLCD y estimacion local barata de composicion.

5. Evaluacion que podemos agregar:
   - Pearson por clase.
   - Calibracion de proporciones.
   - Error por region.
   - Sensibilidad a taxonomia NLCD.
   - Baselines espectrales simples usando RGB/NIR/NDVI.

### Riesgo conceptual para E1

Nuestro entrenamiento actual usa target a nivel chip derivado de NLCD ya colapsado, no una bolsa regional como el paper.

Eso hace que nuestro problema sea mas facil:

```text
Paper:
supervision de entrenamiento = proporcion por comuna
evaluacion = chip-level

E1 actual:
supervision de entrenamiento = proporcion por chip
evaluacion = chip-level
```

Asi que nuestro E1 actual no es LLP fuerte. Es una regresion supervisada por chip usando una etiqueta ruidosa/coarse derivada de NLCD.

Esto explica por que Pearson salio alto: la tarea es util, pero no tan dura como la del paper.

### Implicacion experimental

Necesitamos separar tres niveles de dificultad:

```text
E1a: chip target
NAIP chip -> proporcion NLCD dentro del chip

E1b: bag/region target
NAIP chips dentro de region -> perdida contra proporcion agregada por region

E1c: segmentacion debil
NAIP chip -> mapa/proporciones, entrenado solo con bag-level labels
```

El E1 actual corresponde a E1a.

Si queremos acercarnos al aporte LLP real, necesitamos implementar E1b o E1c.

### Experimentos que exige este paper

1. Baseline de media global
   - Predice siempre la media de entrenamiento.

2. Baseline espectral simple
   - Features por chip: medias/desviaciones RGB/NIR, NDVI, percentiles.
   - Ridge, random forest o MLP pequeno.

3. Baseline CNN pequena
   - Algo tipo downconv adaptado a NAIP.
   - Pocos miles de parametros.

4. DINOv3 frozen
   - Nuestra linea actual.

5. LLP real por region
   - Entrenar con proporciones agregadas a nivel region/AOI.
   - Evaluar contra las proporciones chip-level derivadas de NLCD.

### Lectura honesta para nuestro proyecto

Este paper baja la novedad de E1a. Pero fortalece una direccion mas interesante:

> comparar si un foundation model congelado mejora la estimacion de proporciones de alta resolucion frente a baselines pequenos, especialmente cuando las etiquetas son ruidosas y vienen de NLCD a otra resolucion.

La pregunta buena ya no es:

> podemos predecir proporciones?

La pregunta buena es:

> cuando vale la pena usar DINOv3 frozen en lugar de un modelo pequeno o features espectrales simples para estimar composicion local NAIP-NLCD?

### Decision inmediata

Antes de entrenar mas modelos DINO, crear estos baselines:

- `mean_baseline`
- `spectral_ridge`
- `spectral_random_forest` o `spectral_mlp`
- `small_downconv`

Despues comparar contra:

- `e1_mlp_head`
- `e1_residual_head`

Metricas minimas:

- MAE overall.
- MAE por clase.
- RMSE.
- Pearson por clase.
- Error por region.
- Calibracion mean_pred vs mean_target.

## Paper 2: Learning with less: label-efficient land cover classification at very high spatial resolution

Referencia consultada localmente: `Learning with less label-efficient land cover classification at very high spatial resolution.pdf`

Referencia: Dakota Hester, Vitor S. Martins, Lucas B. Ferreira y Thainara M. A. Lima. Science of Remote Sensing, 2026. DOI: 10.1016/j.srs.2026.100397. Preprint arXiv:2511.03004v2.

### Pregunta del paper

Quieren producir land cover a 1 m con pocas etiquetas manuales, usando self-supervised learning sobre NAIP.

La pregunta central es:

```text
con muchas imagenes NAIP sin etiqueta
+ pocas muestras densamente anotadas
-> se puede entrenar segmentacion semantica estatal de 1 m?
```

Esto es mucho mas cercano a una promesa de "label-efficient land cover de muy alta resolucion" que el paper 1.

### Datos

- Sensor: NAIP a 1 m.
- Bandas usadas: CIR de 3 canales, NIR/R/G.
- Area: Mississippi completo.
- Anios: entrenan/aplican sobre 2023 y prueban generalizacion hacia 2016.
- Imagen procesada: aproximadamente 1.0 TB de NAIP compuesto.
- Unlabeled pretraining:
  - 377,921 parches sin etiqueta.
  - 256 x 256 pixeles.
- Fine-tuning supervisado:
  - 1,000 parches densamente anotados.
  - Experimentos con 250, 500 y 750 parches.
- Evaluacion final:
  - 25,000 puntos manualmente verificados.
- Escala del producto:
  - mas de 123 mil millones de pixeles clasificados a 1 m.

### Rol de NLCD

NLCD no es la etiqueta final de entrenamiento.

Lo usan para seleccionar muestras:

```text
NLCD 2023 a 30 m
-> histogramas zonales por parche NAIP
-> PCA
-> K-means con 250 estratos
-> 4 muestras por estrato
-> 1,000 parches candidatos para anotacion manual
```

Esto es importante para nosotros: ellos usan NLCD como instrumento de muestreo/estratificacion, no como supervision directa ruidosa.

### Taxonomia

Trabajan con 8 clases:

- open water.
- impervious structures.
- impervious surfaces.
- barren land.
- tree canopy / woody vegetation.
- low vegetation / herbaceous.
- cultivated crops.
- unclassified / shadow.

Esta taxonomia es mucho mas informativa que nuestro colapso actual de 4 clases:

```text
vegetation
soil/barren
water
urban
```

Ademas separan dos distinciones que para nosotros estan ocultas:

- urban = impervious structures vs impervious surfaces.
- vegetation = tree canopy vs herbaceous vs cultivated crops.

### Modelos evaluados

Preentrenan un ResNet-101 con:

- BYOL.
- MoCoV2.
- ImageNet + BYOL.
- ImageNet + MoCoV2.
- ImageNet only como comparacion.

Luego transfieren el encoder a arquitecturas de segmentacion:

- FCN.
- U-Net.
- Attention U-Net.
- DeepLabV3+.
- UPerNet.
- PAN.

No usan DINOv3, y no usan ViT como linea principal. Su mejor ruta practica es CNN + self-supervised pretraining de dominio + U-Net/ensemble.

### Resultados

Resultado principal reportado:

```text
87.14% overall accuracy
75.58% macro F1
```

con un ensemble de los mejores U-Net.

En 2016 reportan:

```text
overall accuracy 84.78%
macro F1 73.65%
```

El patron de errores es clave:

- Muy buenos resultados en agua abierta y bosque.
- Dificultad fuerte entre cropland, herbaceous y barren.
- Barren tiende a subclasificarse.
- Impervious surfaces se confunde con barren.
- Watercraft y sun glint contaminan agua.
- Sombras afectan la clase unclassified.

Esto coincide con nuestras dudas sobre "soil": no es una clase fisica limpia. Incluso con anotacion manual y segmentacion, barren se mezcla con herbaceo, cultivos secos e impervious.

### Que nos quita

Este paper cubre muy bien una formulacion que no debemos reclamar como novedosa:

```text
NAIP 1 m
+ pocas etiquetas manuales
+ self-supervised learning
+ land cover multiclase
+ producto de alta resolucion
```

Si nuestro pitch fuera:

> hacemos clasificacion land cover a 1 m con pocas etiquetas y SSL

entonces este paper ya esta encima.

Tambien nos obliga a no sobreinterpretar un buen MAE/Pearson de E1. Ellos validan con 25,000 puntos manuales. Nosotros estamos midiendo contra NLCD colapsado, que es una etiqueta gruesa y ruidosa.

### Que nos deja

Nuestro espacio no es "mejor segmentacion NAIP con pocas etiquetas" todavia.

El espacio defendible, por ahora, seria:

1. Supervision sin anotacion manual densa:
   - Ellos tienen 1,000 parches manuales.
   - Nosotros exploramos cuanto se puede aprender solo de NLCD/coarse labels.

2. Estimacion de composicion, no segmentacion:
   - Ellos producen mapa pixel-level.
   - E1 actual predice proporciones por chip.

3. Auditoria NAIP-NLCD:
   - Ellos usan NLCD para muestreo.
   - Nosotros podemos estudiar sistematicamente como se transfiere o falla NLCD 30 m sobre NAIP 1 m.

4. Foundation model congelado:
   - Ellos preentrenan ResNet-101 con BYOL/MoCo en NAIP.
   - Nosotros probamos DINOv3 frozen + cabeza ligera.
   - Pero esto solo vale si comparamos contra baselines simples y CNNs pequenas.

5. Cobertura geografica diversa:
   - Ellos se concentran en Mississippi.
   - Nosotros estamos armando regiones pequenas pero distribuidas por EE.UU.

### Comparacion directa con E1 actual

| Eje | Hester et al. | E1 actual |
| --- | --- | --- |
| Sensor | NAIP 1 m CIR | NAIP 1 m RGB/NIR |
| Target | pixel-level land cover manual | proporcion chip-level derivada de NLCD |
| Etiquetas | 1,000 parches manuales + 25,000 puntos eval | NLCD colapsado a 4 clases |
| NLCD | estratificacion de muestras | supervision/target |
| Modelo | ResNet-101 SSL + segmentadores | DINOv3 frozen + cabeza |
| Salida | mapa 1 m de 8 clases | vector de proporciones por chip |
| Validacion | puntos manuales independientes | test split contra NLCD |
| Dificultad | mas alta | mas facil |

### Riesgo conceptual para nuestro "soil"

Este paper confirma que `barren land` es una clase dificil aun con datos buenos.

Nuestro `soil` actual realmente es:

```text
NLCD 31 barren land -> soil/barren
```

No representa todo el suelo visible en NAIP:

- suelo agricola expuesto puede estar en cultivated crops.
- caminos de tierra pueden confundirse con impervious/barren.
- playas, minas, dunas y salares tienen firmas distintas.
- zonas herbaceas secas pueden parecer suelo.

Por eso el nombre correcto en E1 deberia ser `barren` o `soil_barren`, no `soil` a secas.

### Implicacion para arquitectura

Mejorar solo la cabeza de DINO no resuelve el problema cientifico principal.

Este paper sugiere que hay que separar tres cosas:

```text
representacion visual
taxonomia/label noise
tipo de supervision
```

Una cabeza residual puede mejorar el ajuste, pero si el target viene de NLCD colapsado, el techo real puede estar dominado por ruido de etiqueta y por mezcla de clases.

Por tanto, los siguientes modelos deben contestar preguntas especificas:

1. DINO frozen gana a features espectrales simples?
2. DINO frozen gana a una CNN pequena entrenada desde cero?
3. El colapso de 4 clases es el cuello de botella?
4. Usar raw NLCD con mas clases mejora o empeora?
5. Cuanto cambia el resultado al evaluar por region vs por chip?

### Experimentos que exige este paper

1. Exportar o conservar NLCD raw.
   - No volver a bajar solo el colapso.
   - El colapso debe ser una decision de preprocessing local.

2. Renombrar la clase `soil`.
   - Usar `barren` o `soil_barren`.
   - Evitar claims sobre "soil" fisico.

3. Crear una taxonomia intermedia.
   - `water`
   - `built`
   - `barren`
   - `tree`
   - `low_vegetation`
   - `crop`
   - `shadow/ignore` si existe fuente adecuada.

4. Agregar baselines obligatorios.
   - mean baseline.
   - spectral ridge/random forest con RGB/NIR/NDVI.
   - CNN pequena.
   - DINO frozen MLP.
   - DINO frozen residual head.

5. Agregar validacion independiente pequena.
   - Aunque sea 200-500 puntos/parches revisados manualmente.
   - Sin esto solo podemos decir "aprende NLCD", no "aprende land cover real".

6. Comparar contra el enfoque de muestreo del paper.
   - Usar NLCD raw para estratificar regiones/chips.
   - No solo elegir AOIs a mano.

### Lectura honesta para nuestro proyecto

Este paper es mas amenazante que el paper 1 para cualquier argumento de "NAIP 1 m + pocas etiquetas + land cover".

Pero no mata una linea mas precisa:

> estimacion barata de composicion local y auditoria de etiquetas coarse NLCD sobre NAIP 1 m usando foundation models congelados y baselines simples, sin anotacion manual densa.

Si queremos convertir esto en trabajo fuerte, el aporte no debe ser "tengo buen accuracy". Debe ser algo como:

> cuanto se puede extraer de etiquetas nacionales coarse cuando no tenemos anotacion manual, y donde falla esa transferencia a 1 m?

### Decision inmediata despues de este paper

No conviene seguir solo con mas epochs de DINO.

Orden recomendado:

1. Hacer baselines simples.
2. Cambiar `soil` a `barren`/`soil_barren`.
3. Exportar NLCD raw en los siguientes lotes.
4. Rehacer el colapso localmente, no en GEE.
5. Disenar E2 con taxonomia mas fina.
6. Reservar E3 para validacion manual pequena o segmentacion real.

## Paper 3: Large Scale High-Resolution Land Cover Mapping with Multi-Resolution Data

Referencia consultada localmente: `Large Scale High-Resolution Land Cover Mapping with Multi-Resolution Data.pdf`

Referencia: Caleb Robinson, Le Hou, Kolya Malkin, Rachel Soobitsky, Jacob Czawlytko, Bistra Dilkina y Nebojsa Jojic. CVPR, 2019.

Codigo reportado por los autores: https://github.com/calebrob6/land-cover

### Pregunta del paper

Quieren producir land cover de alta resolucion a escala continental usando etiquetas de diferentes resoluciones.

El problema es muy cercano a nuestro eje NAIP-NLCD:

```text
NAIP 1 m
+ etiquetas manuales high-res solo en Chesapeake
+ Landsat 30 m
+ NLCD 30 m
-> mapa high-res de land cover para todo EE.UU.
```

Este paper es el mas directamente solapado con la idea general de usar NLCD para mejorar o supervisar modelos sobre NAIP.

### Datos

- Imagen high-res:
  - NAIP a 1 m.
  - Anios 2011-2016.
  - 2-3 capas temporales por ubicacion.
- Imagen low-res:
  - Landsat 8 a 30 m.
  - Compuestos leaf-on y leaf-off con datos 2013-2017.
- Etiquetas high-res:
  - Chesapeake Conservancy, 1 m.
  - Basadas en imagenes 2013-2014.
  - Cubren Chesapeake Bay watershed.
- Etiquetas low-res:
  - NLCD 2011 a 30 m.
  - 16 clases en EE.UU. continental.
- Clases high-res:
  - water.
  - forest.
  - field.
  - impervious surfaces.
- Volumen:
  - reportan alrededor de 165 TB combinando fuentes.
  - inferencia final sobre mas de 8 trillones de pixeles.

### Metodos de fusion multi-resolucion

El paper propone cuatro trucos principales:

1. Low-Resolution Input Augmentation (`LR`)
   - Concatenan Landsat 30 m remuestreado con NAIP 1 m.
   - La idea es que Landsat suaviza variaciones locales de color/calidad de NAIP.

2. Label Overloading (`LO`)
   - Parean las mismas etiquetas high-res con NAIP de otros anos.
   - Asumen que land cover cambia poco en intervalos cortos.
   - Esto aumenta robustez a diferencias de sensor, ano y apariencia.

3. Input Color Augmentation (`Color`)
   - Atacan el sobreajuste a color local de NAIP.
   - Importante porque NAIP no esta estandarizado nacionalmente.

4. Super-Resolution Loss (`SR`)
   - Usan NLCD 30 m como supervision debil adicional.
   - Para cada clase NLCD, definen una distribucion esperada de clases high-res.
   - La perdida empuja la distribucion de predicciones high-res dentro de cada bloque low-res a parecerse a esa distribucion esperada.

La parte `SR` es central para nosotros. No hacen un colapso directo tipo:

```text
NLCD class -> one high-res class
```

Hacen algo mas probabilistico:

```text
NLCD class c -> distribucion sobre clases high-res
```

Por ejemplo, una clase desarrollada de NLCD puede implicar una mezcla de impervious, forest y field.

### Modelos y baselines

Evalua:

- Random Forest.
- U-Net.
- U-Net Large.
- FC-DenseNet.
- Un baseline de domain adaptation adversarial.

Entrenamiento:

- ~100,000 parches de 240 x 240 pixeles con etiquetas high-res.
- Si usan `SR` o domain adaptation, agregan ~150,000 parches extra de EE.UU.
- En el caso `SR`, esos parches extra tienen etiquetas NLCD low-res.

### Resultados

Sin fusion multi-resolucion, los modelos generalizan mal.

Con fusion, el mejor resultado reportado en la tabla principal es:

```text
Training: South Chesapeake
Model: U-Net Large
Fusion: SR + LR + Color + LO

North Chesapeake:
  Accuracy 90.68%
  Jaccard 76.60%

Iowa:
  Accuracy 93.35%
  Jaccard 71.32%
```

Tambien remarcan que aumentar capacidad tiene retornos pequenos: U-Net Large mejora poco sobre U-Net. La mejora grande viene de la fusion de datos, no solo de una red mas grande.

Para el mapa continental:

- Usan etiquetas high-res de todo Chesapeake.
- Usan NLCD low-res de todo EE.UU.
- Generan un mapa high-res de EE.UU. continental.
- Reportan una consistencia promedio con NLCD de 87.03%.
- La inferencia tomo alrededor de una semana en 40 K80 GPUs.

### Caso de Iowa con expertos

Hacen una prueba practica en Middle Cedar watershed, Iowa:

- Area: 6260 km2.
- Expertos corrigen aproximadamente 1.1% del area.
- Ese QA tomo 30 horas.
- Usan esas correcciones para ajustar probabilidades del modelo.
- Reportan que corrigen 89.7% de los errores del modelo original bajo su supuesto de errores sistematicos.

Este punto es importante: incluso con un mapa nacional, asumen ciclo humano de QA/correccion. No presentan el modelo como completamente autonomo.

### Que nos quita

Este paper ya cubre una formulacion muy cercana:

```text
NAIP 1 m
+ NLCD 30 m
+ weak supervision multi-resolution
+ land cover high-res a gran escala
```

Por tanto, nuestro aporte no puede ser:

> usar NLCD para entrenar land cover sobre NAIP

Eso ya esta hecho, y con una formulacion mas fuerte que nuestro E1 actual porque ellos:

- hacen segmentacion pixel-level.
- usan high-res labels reales de Chesapeake.
- usan NLCD como supervision debil adicional.
- prueban generalizacion geografica.
- producen mapa continental.

Tambien nos quita la idea de que basta con una red grande. El paper muestra que la generalizacion mejora por diseno de datos/perdida, no solo por arquitectura.

### Que nos deja

Todavia hay espacio si cambiamos la pregunta.

1. Sin etiquetas high-res manuales:
   - Ellos dependen de Chesapeake Conservancy para etiquetas high-res.
   - Nosotros podemos explorar el caso "solo NLCD/coarse labels + NAIP", sin un bloque high-res inicial.

2. Foundation model congelado:
   - Ellos usan CNNs entrenadas para la tarea.
   - Nosotros podemos preguntar si un embedding DINOv3 frozen reduce la necesidad de entrenar segmentadores grandes.

3. Proporcion/composicion por chip:
   - Ellos producen segmentacion.
   - Nosotros podemos estudiar estimacion de mezcla por chip como producto intermedio y como diagnostico de etiquetas.

4. Auditoria de taxonomia:
   - Ellos reducen high-res a 4 clases: water, forest, field, impervious.
   - Nosotros estamos preocupados por `barren/soil`, una clase que no esta separada en su taxonomia high-res.

5. Evaluacion de colapsos NLCD:
   - Ellos usan una tabla probabilistica NLCD -> clases high-res.
   - Nosotros podemos comparar colapsos duros contra colapsos probabilisticos/locales.

### Comparacion directa con E1 actual

| Eje | Robinson et al. | E1 actual |
| --- | --- | --- |
| Sensor high-res | NAIP 1 m | NAIP 1 m |
| Fuente low-res | Landsat 30 m + NLCD 30 m | NLCD 30 m |
| Etiquetas high-res | Chesapeake 1 m | ninguna |
| Clases | water, forest, field, impervious | vegetation, soil/barren, water, urban |
| Uso de NLCD | supervision debil con distribuciones por clase | target colapsado por chip |
| Modelo | U-Net / FC-DenseNet / RF | DINOv3 frozen + cabeza |
| Salida | segmentacion pixel-level | proporciones por chip |
| Escala | EE.UU. continental | AOIs pequenas |
| Evaluacion fuerte | North Chesapeake, Iowa, QA experto | split contra NLCD |

### Implicacion para nuestro colapso NLCD

Este paper refuerza que un colapso duro es demasiado pobre.

La alternativa mas defendible es:

```text
NLCD raw
-> tabla probabilistica o configurable
-> targets de proporcion
-> experimentos con varias taxonomias
```

En lugar de:

```text
NLCD raw
-> 4 clases fijas en GEE
-> perder informacion para siempre
```

Esto responde directamente a nuestra duda anterior: si ya bajamos NLCD colapsado, sirve para E1 exploratorio, pero para base de datos seria mejor bajar NLCD completo y colapsar localmente.

### Relacion con nuestro E1a/E1b/E1c

El `SR loss` del paper se parece mas a E1c que a E1a:

```text
E1a:
chip NAIP -> proporcion NLCD dentro del chip

Robinson SR:
NAIP pixel predictions -> distribucion esperada dentro de bloque NLCD

E1c:
segmentacion/proporciones entrenadas con supervision coarse
```

Nuestro E1 actual es mas facil porque usamos el target de proporcion ya calculado por chip. Robinson empuja predicciones high-res a ser consistentes con etiquetas low-res mientras aprende segmentacion.

### Experimentos que exige este paper

1. Baseline Random Forest o spectral model.
   - Robinson lo incluye.
   - Nosotros tambien lo necesitamos.

2. Baseline CNN pequena o U-Net ligera.
   - No basta DINO.
   - Hay que ver si la mejora viene del foundation model o de la senal NAIP/NLCD.

3. Raw NLCD.
   - Exportar completo.
   - Mantener clases originales.
   - Crear colapsos locales reproducibles.

4. Colapso probabilistico.
   - Probar una matriz NLCD -> target classes.
   - Comparar contra colapso duro.

5. Split geografico real.
   - Reportar por region.
   - No mezclar chips vecinos entre train/test.

6. Evaluacion de consistencia.
   - Ademas de MAE/Pearson, medir consistencia con NLCD por clase raw.
   - Identificar AOIs donde NAIP contradice NLCD.

7. No prometer mapa high-res todavia.
   - Sin validacion manual o etiquetas high-res, E1 debe ser "proxy/auditoria/composicion", no land cover final.

### Lectura honesta para nuestro proyecto

Este paper baja mucho la novedad de cualquier narrativa tipo:

> multi-resolution NAIP + NLCD para land cover de alta resolucion

La salida mas seria es formular una pregunta mas pequena pero clara:

> se puede usar un foundation model congelado para estimar composicion local NAIP-NLCD y detectar inconsistencias de etiquetas coarse, sin high-res labels manuales?

Eso si queda distinto:

- no necesita Chesapeake high-res labels.
- no intenta segmentacion final desde el inicio.
- puede enfocarse en incertidumbre, colapsos taxonomicos y calidad de supervision.
- puede evaluar si DINOv3 aporta algo frente a RF/CNN simple.

### Decision inmediata despues de este paper

Este paper confirma que E1 debe tratarse como experimento exploratorio, no como contribucion final.

Prioridad tecnica:

1. Cerrar E1 con baselines y reporte honesto.
2. Cambiar el nombre `soil` a `barren`.
3. Preparar export GEE con NLCD raw.
4. Crear preprocessing local para colapsos.
5. Implementar un baseline tipo `spectral_random_forest`.
6. Disenar E2 alrededor de raw NLCD + taxonomias + splits geograficos.
7. Solo despues considerar una perdida tipo SR/bag-level si queremos acercarnos al paper de Robinson.
