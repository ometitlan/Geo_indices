# Datos locales

Esta carpeta no distribuye datasets. Git conserva únicamente este documento;
GeoTIFF, manifests, features y demás artefactos derivados permanecen locales.

```text
data/
├── raw/
│   ├── e0/<region>/
│   │   ├── naip.tif
│   │   └── nlcd_raw.tif
│   └── e0_downloads/           lotes originales descargados
└── processed/
    ├── e1/                     manifests E1
    └── e2/
        ├── chips_e2_6class.jsonl
        ├── chips_e2_8class.jsonl
        └── features/           arrays DINOv3 cacheados
```

Estado local auditado:

- 485 regiones organizadas;
- 360 regiones procedentes de la expansión V3;
- 24,785 chips en los manifests E2 de seis y ocho clases.

Los datos provienen de NAIP y NLCD mediante Google Earth Engine. Cada usuario
debe generar o conseguir los datos respetando las condiciones de las fuentes.
No usar `git add -f` dentro de esta carpeta.
