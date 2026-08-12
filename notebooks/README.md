# Notebooks

El primer trabajo va aqui porque todavia estamos validando supuestos.

## Orden

1. `00_e0_visual_vit_alignment.ipynb`
   - Ver NAIP/NLCD.
   - Entender el tratamiento RGB para DINOv3 ViT.
   - Revisar features y tokens espaciales.
   - Confirmar empalme espacial antes de escribir scripts definitivos.

2. `01_e2_feature_analysis_baselines.ipynb`
   - Auditar abundancia, pureza y mezcla de las seis clases E2.
   - Revisar separacion geografica de train/validation/test.
   - Visualizar la estructura de los features DINOv3 con PCA.
   - Medir un SVM lineal para clase dominante.
   - Comparar baseline constante, LinearSVR y MLP para proporciones.
   - Comparar validation y test geografico sin entrenar sobre ellos.
   - Marcar el test actual como holdout exploratorio ya consumido.

## Scripts E1

Despues de validar E0, el primer baseline entrenable es E1:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\build_e1_chip_manifest.py
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\summarize_e1_manifest.py
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\train_e1_enhanced.py --epochs 5 --batch-size 16
```

E1 usa chips NAIP `224x224` y targets NLCD por area. El modelo es DINOv3
congelado en modo `enhanced` y una cabeza MLP para predecir las cuatro
proporciones.

## Kernel recomendado

Los notebooks necesitan `rasterio`, `torch`, `transformers`, `numpy`,
`matplotlib`, `pandas`, `scikit-learn` y `PIL`. El kernel `IA2` puede fallar
si mezcla instalaciones de `torch` de Conda y pip.

Opcion rapida si ya existe el entorno `pytorch`:

```powershell
conda install -n pytorch -c conda-forge rasterio
C:\ProgramData\Anaconda3\envs\pytorch\python.exe -m ipykernel install --user --name agro-pytorch --display-name "Agro ViT (pytorch)"
```

Opcion limpia desde la raiz del repo:

```powershell
conda env create -f environment.yml
conda activate agro-vit
python -m ipykernel install --user --name agro-vit --display-name "Agro ViT"
```
