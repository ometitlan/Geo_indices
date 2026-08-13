# E4: estimación de un índice socioeconómico a partir de chips agrupados

## Estado

Propuesta básica. Todavía no se han descargado índices, construido la unión
geográfica ni entrenado modelos.

Este documento recupera la discusión inicial para que una persona nueva en el
proyecto pueda entender la idea, las decisiones ya tomadas y los puntos que
siguen abiertos.

## Pregunta

¿La apariencia visual agregada de los chips disponibles dentro de un tracto
censal contiene señal suficiente para estimar un índice socioeconómico de ese
tracto?

El primer objetivo propuesto es la **tasa de pobreza del tracto censal**. La
misma estructura permitiría evaluar después ingreso mediano, vulnerabilidad u
otros índices regionales.

Este primer ejercicio debe demostrar, sobre todo, que es posible construir de
manera correcta y auditable la relación:

```text
chip -> tracto censal (GEOID) -> índice oficial
```

## Unidad de análisis

El índice pertenece al tracto censal, no al chip ni necesariamente a las
regiones originales usadas en E0-E2.

```text
Tracto 101: índice de pobreza = 0.18
├── chip 003, procedente de la región A
├── chip 007, procedente de la región A
├── chip 012, procedente de la región B
└── chip 020, procedente de la región B
```

Las regiones originales se conservan como información de procedencia, pero los
chips se vuelven a agrupar usando el tracto censal que los contiene. Una región
original puede aportar chips a más de un tracto si cruza sus límites.

No se interpreta que un chip individual tenga, por ejemplo, `18 %` de pobreza.
La etiqueta describe al tracto completo y la colección de chips es una muestra
visual incompleta de ese territorio.

## Construcción de la correlación espacial

Esta es la etapa central del experimento y debe completarse antes de diseñar
modelos más complejos.

### Fuentes del piloto en Estados Unidos

- Polígonos de tractos censales: TIGER/Line del U.S. Census Bureau.
- Índice inicial: ACS 5-year, tabla `B17001`.
- Numerador de pobreza: `B17001_002E`.
- Población con estatus de pobreza determinado: `B17001_001E`.

La etiqueta se calcula como:

```text
poverty_rate = B17001_002E / B17001_001E
```

Se debe fijar una sola versión temporal compatible de tractos y ACS. También se
deben conservar los márgenes de error de ACS, aunque no entren en el primer
baseline.

Referencias oficiales:

- <https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.2020.html>
- <https://api.census.gov/data/2022/acs/acs5/groups/B17001.html>

### Procedimiento

1. Recuperar la geometría y el sistema de coordenadas de cada chip.
2. Reproyectar chips y tractos a un CRS común apropiado.
3. Calcular la intersección espacial entre cada chip y los tractos.
4. Asignar el chip al tracto que cubra la mayor parte de su superficie.
5. Marcar o excluir chips ambiguos que estén demasiado divididos entre
   tractos. Usar el centroide puede conservarse como baseline de control, pero
   no como única verificación.
6. Unir el `GEOID` obtenido con la tabla del índice oficial.
7. Agrupar los chips por `GEOID`.

La tabla de asociación mínima tendrá esta forma:

| chip_id | source_region_id | tract_geoid | overlap_ratio | image_path |
|---|---|---|---:|---|
| chip_003 | region_A | 06073008327 | 1.00 | ruta local |
| chip_012 | region_B | 06073008327 | 0.94 | ruta local |

La tabla de objetivos será independiente:

| tract_geoid | poverty_rate | poverty_population | universe_population | margin_of_error |
|---|---:|---:|---:|---:|
| 06073008327 | 0.184 | valor ACS | valor ACS | valor ACS |

Los datos completos, geometrías e imágenes permanecerán locales. Git solo debe
contener scripts, configuración, documentación y resultados compactos.

## Compuerta de viabilidad: antes de entrenar

La base actual fue seleccionada para estudiar coberturas de suelo y no para
representar la diversidad socioeconómica. Por eso, después de la unión espacial
se debe generar un informe con:

- número de chips asociados y rechazados;
- número de tractos únicos;
- chips por tracto: mínimo, mediana, máximo y distribución;
- distribución y varianza del índice;
- estados, ciudades y tipos de territorio cubiertos;
- proporción observada de cada tracto;
- tractos sin población o con denominador inválido;
- mapa de chips, límites y asignaciones para inspección visual;
- duplicados o fuga entre tractos.

Si hay pocos tractos, muy poca variación del índice o una cobertura territorial
muy sesgada, el resultado correcto será ampliar o rediseñar la muestra antes de
entrenar. Una gran cantidad de chips no compensa una cantidad pequeña de
tractos, porque el número real de etiquetas independientes es el número de
tractos.

## Entrada del primer modelo

El primer ejercicio usará solamente las imágenes RGB de alta resolución tal
como se ven. La otra fuente o resolución de imágenes se reserva para una
comparación posterior. Esto permite comprobar primero la señal del input más
directo sin confundir el resultado con una fusión multimodal.

Cada chip se procesa independientemente con DINOv3:

```text
chip RGB -> DINOv3 congelado -> embedding del chip
```

DINOv3 relaciona mediante self-attention los parches que están dentro de un
chip. En este baseline no existe comunicación entre chips vecinos.

## Arquitectura básica

Cada ejemplo de entrenamiento es un tracto. Para controlar la memoria se
seleccionan aleatoriamente `K` chips del tracto en cada época:

```text
K chips aleatorios de un tracto
        ↓ DINOv3, chip por chip
K embeddings
        ↓ promedio
embedding del tracto
        ↓ regresión lineal o MLP pequeño
índice estimado del tracto
        ↓
MSE contra el índice oficial del tracto
```

Formalmente, si `S_t` es la muestra de `K` chips del tracto `t`:

```text
z_t     = mean({DINOv3(x_i) : i in S_t})
y_hat_t = head(z_t)
loss_t  = MSE(y_hat_t, y_t)
```

El objetivo se estandariza usando solo las estadísticas del conjunto de
entrenamiento. DINOv3 se mantiene congelado inicialmente y sus embeddings se
pueden almacenar localmente para reducir memoria y tiempo.

La pérdida se calcula una vez por tracto, no una vez por chip. Así, un tracto
con muchos chips no domina automáticamente a otro con pocos chips y no se
impone la afirmación incorrecta de que cada chip posee individualmente el
índice regional.

En cada época pueden elegirse chips diferentes. Durante evaluación, todos los
chips disponibles se procesan en lotes pequeños y se acumula su embedding
promedio, sin cargarlos simultáneamente en memoria.

## Baselines mínimos

Antes de introducir atención deben compararse:

1. Predicción constante: media del índice en entrenamiento.
2. Regresión lineal sobre la media de embeddings DINOv3.
3. MLP pequeño sobre la media de embeddings.
4. Opcional: variables simples de cobertura de suelo sin imagen RGB.

La comparación entre regresión lineal y MLP permite comprobar si existe señal
antes de atribuir mejoras a una arquitectura compleja.

## Separación y evaluación

El split se realiza por tracto, nunca por chip. Todos los chips de un `GEOID`
deben permanecer juntos.

Para el primer diagnóstico se registrarán:

- MAE y RMSE del índice;
- coeficiente de Pearson;
- correlación de Spearman;
- sesgo medio;
- gráfico observado contra predicho;
- residuales por tracto y por región geográfica;
- dispersión entre predicciones obtenidas con distintas muestras aleatorias de
  `K` chips.

Una correlación positiva no basta por sí sola: el modelo debe superar la media,
tener errores razonables y mantener desempeño al evaluar tractos o zonas que no
participaron en entrenamiento. Después del prototipo se debe usar validación
geográfica por ciudad, condado o estado.

## Riesgos de interpretación

- La apariencia de un territorio no equivale a la condición de cada persona.
- Los chips actuales pueden cubrir solo una fracción del tracto.
- El índice puede reflejar fenómenos no visibles desde el aire.
- Los tractos vecinos pueden estar correlacionados y producir una evaluación
  demasiado optimista si el split no es geográfico.
- ACS es una estimación con incertidumbre y no una etiqueta exacta.
- Este piloto estima un indicador regional; no identifica personas pobres ni
  establece causalidad.

## Espacios para mejoras posteriores

Solo después de validar la asociación geográfica y el baseline:

- comparar imágenes de alta resolución con la segunda fuente de imágenes;
- combinar imágenes diurnas con luces nocturnas;
- sustituir el promedio por attention pooling entre chips;
- incorporar coordenadas y relaciones entre chips vecinos;
- usar múltiples escalas para representar contexto local y regional;
- ajustar parcialmente DINOv3;
- ponderar chips por superficie o representatividad del tracto;
- modelar explícitamente la incertidumbre y los márgenes de error de ACS;
- predecir varios componentes socioeconómicos mediante aprendizaje multitarea;
- trasladar el diseño a AGEB e índices de marginación de México.

Estas son extensiones, no dependencias del primer experimento.

## Plan de implementación

### Fase 0: auditoría espacial

- localizar y validar geometrías de chips;
- descargar tractos e índice;
- construir `chip -> GEOID -> índice`;
- generar tablas y mapas de control;
- decidir si la cobertura es suficiente.

### Fase 1: baseline regional

- extraer o reutilizar embeddings DINOv3;
- crear un dataset cuyo elemento sea un tracto;
- muestrear `K` chips por tracto;
- promediar embeddings;
- entrenar regresión lineal y MLP con MSE;
- evaluar por tracto.

### Fase 2: validación y mejoras

- repetir con varias semillas y valores de `K`;
- aplicar validación geográfica;
- comparar otras imágenes o variables;
- probar atención únicamente si el promedio establece un baseline útil.

## Criterio para considerar completado el primer ejercicio

- La unión `chip -> tracto -> índice` es reproducible y fue inspeccionada.
- Se conoce la cobertura real: tractos, chips por tracto y distribución del
  índice.
- No existe fuga de un mismo tracto entre splits.
- La regresión lineal y el MLP se compararon con la media de entrenamiento.
- Las métricas se reportan a nivel de tracto.
- Las limitaciones de cobertura y significado social están documentadas.
- Los artefactos pesados y los datos permanecen fuera de Git.

