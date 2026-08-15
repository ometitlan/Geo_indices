# Método E4: índices regionales desde imágenes de alta resolución

## Pregunta

¿La composición visual de un tracto censal contiene señal suficiente para
estimar un indicador socioeconómico agregado, comenzando por la tasa de pobreza
ACS?

Este ejercicio es predictivo y ecológico. No intenta explicar las causas de la
pobreza ni inferir condiciones de personas o viviendas individuales.

## Unidad de análisis

Una observación supervisada es un tracto:

```text
tracto t
  chips: x_t1, x_t2, ..., x_tn
  objetivo único: y_t = poverty_rate ACS
```

DINOv3 procesa cada chip independientemente. La comunicación entre chips ocurre
sólo al agregarlos en una representación del tracto. La pérdida se evalúa una
vez por tracto.

## Fuentes

- Imágenes RGB NAIP de alta resolución.
- Geometrías TIGER/Line 2022.
- ACS 2018–2022, tabla `B17001`.

```text
poverty_rate = B17001_E002 / B17001_E001
```

Se excluyen universos menores de 500 personas. La llave estable es el GEOID de
11 dígitos del tracto.

## Asociación espacial

El pipeline no asigna una etiqueta a una imagen por cercanía del centroide. En
su lugar:

1. selecciona tractos elegibles con ACS y TIGER;
2. construye ventanas de 224 × 224 m en EPSG:5070;
3. exige al menos 90% de la ventana dentro del tracto;
4. evita solapamientos;
5. elige un único año NAIP por tracto que maximiza cobertura completa;
6. descarga sólo ventanas de COG remotos, no mosaicos completos.

Los tractos compactos pueden tener menos ventanas. Repetir o solapar imágenes
para igualar bolsas no crea información territorial nueva.

## Representación visual

Cada chip produce un vector DINOv3 congelado de 384 dimensiones. Las
representaciones regionales probadas son:

- media;
- media y desviación estándar;
- bolsas aleatorias con media y desviación;
- atención MIL de una cabeza.

La arquitectura vigente es:

```text
hasta 64 embeddings de una bolsa
  -> media + desviación estándar: 768
  -> Linear(768, 32)
  -> activación + dropout
  -> Linear(32, 1)
  -> pobreza estandarizada
```

Cada tracto genera cuatro bolsas sin reemplazo por época. Los tractos pequeños
usan todos sus chips. La loss es Huber sobre el objetivo estandarizado.

## Comparación de arquitecturas

| Modelo | Lectura |
|---|---|
| Constante de train | verifica que el modelo aporte señal |
| Media DINOv3 + lineal | control visual interpretable |
| Media+std + lineal | mide valor marginal de dispersión |
| MLP grande | sobreajustó y no se conserva |
| Bagged MLP pequeño | mejor desarrollo en validación |
| Atención MIL | pesos casi uniformes; complejidad no justificada |

La atención no resolvió el límite muestral. La prioridad actual es aumentar
tractos y condados independientes.

## Separación geográfica

El split canónico se construye por `county_geoid`. Ningún condado puede aparecer
en más de una partición. Los parámetros de normalización se calculan con train.

La base anterior contiene 694 tractos y 328 condados. Su test ya fue consultado
y se considera exploratorio. Después de integrar la expansión de 200 condados,
el split debe reconstruirse desde cero y el nuevo test debe permanecer cerrado.

## Expansión v1

La selección reproducible usa semilla 42, los 48 estados contiguos disponibles,
un condado nuevo por tracto y balance sobre pobreza y densidad.

| Propiedad | Valor |
|---|---:|
| Tractos nuevos | 200 |
| Condados nuevos | 200 |
| Ventanas planeadas | 12,552 |
| Ventanas con cobertura STAC | 12,552 |
| Chips por tracto | 48–64 |
| Tractos con 64 | 166 |

Archivos generados, imágenes, auditorías y cachés permanecen bajo
`data/processed/e4/expansion_v1` y `data/raw/e4/expansion_v1`.

## Criterios antes del siguiente entrenamiento

- completar 12,552 JPEG;
- validar integridad y control visual;
- congelar un manifiesto combinado sin duplicados;
- extraer embeddings con el mismo backbone y preprocesamiento;
- reconstruir split por condado;
- correr constante y controles lineales;
- entrenar cinco semillas del bagged MLP;
- elegir checkpoint sólo con validación;
- abrir test una vez congelada la decisión.

## Límites de interpretación

- La señal visual puede correlacionarse con pobreza sin causarla.
- La etiqueta no permite localizar pobreza dentro del tracto.
- Los errores ACS y diferencias temporales NAIP/ACS deben conservarse como
  metadatos.
- Un modelo útil requiere evaluación por estado, decil de pobreza, densidad y
  tamaño de tracto, no sólo una métrica global.