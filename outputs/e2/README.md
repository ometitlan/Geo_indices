# Salidas E2

Las corridas completas se generan localmente bajo:

```text
outputs/e2/runs/<experiment_name>/
outputs/e2/cross_validation/<experiment_name>/
```

Incluyen checkpoints, logs, predicciones, figuras, snapshots y métricas
detalladas. Todo ese contenido está excluido de Git.

El único resultado numérico curado y versionado es:

```text
outputs/e2/results_summary.yaml
```

La interpretación y las decisiones experimentales viven en
`docs/experiments/`. Un resultado no debe añadirse al resumen hasta tener un
registro que explique dataset, split, selección del checkpoint y limitaciones.
