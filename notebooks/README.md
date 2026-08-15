# Notebooks

Los notebooks versionados son inspecciones reproducibles; sus ejecuciones y
datos permanecen en `outputs/` y `data/`.

1. `00_e0_visual_vit_alignment.ipynb`
   - alineación NAIP/NLCD;
   - preprocesamiento RGB y tokens DINOv3.
2. `01_e2_feature_analysis_baselines.ipynb`
   - soporte de clases y pureza;
   - split geográfico;
   - PCA y controles lineales/MLP.
3. `02_e4_spatial_index_audit.ipynb`
   - relación chip–tracto–ACS;
   - cobertura y distribución territorial;
   - control visual previo al entrenamiento.

Kernel recomendado:

```powershell
conda env create -f environment.yml
conda activate agro-vit
python -m ipykernel install --user --name agro-vit --display-name "Agro ViT"
```

No se versionan notebooks ejecutados con imágenes o tablas embebidas.