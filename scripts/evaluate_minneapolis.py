"""
Evaluación del modelo en Minneapolis
=====================================

Evalúa el modelo entrenado con datos diversos de USA en Minneapolis
para verificar si mejora la generalización.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import rasterio
from rasterio.windows import Window

sys.path.append(str(Path(__file__).parent.parent))

from models.dinov2_deepset import create_dinov2_deepset

# Configuración
PROJECT_DIR = Path(__file__).parent.parent
MINNEAPOLIS_DIR = PROJECT_DIR.parent / "Mineapolis_test"
CHECKPOINT = PROJECT_DIR / "checkpoints" / "dinov2_usa_best.pt"

PATCH_SIZE = 32
NUM_CLASSES = 4
CLASS_NAMES = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']


def extract_test_patches(naip_path, nlcd_path, max_patches=2000):
    """Extrae patches de Minneapolis para evaluación."""
    patches = []
    proportions = []

    print(f"Extrayendo patches de: {naip_path.name}")

    with rasterio.open(naip_path) as naip_src:
        with rasterio.open(nlcd_path) as nlcd_src:
            nlcd_data = nlcd_src.read(1)
            nlcd_transform = nlcd_src.transform
            naip_transform = naip_src.transform

            naip_res = naip_src.res[0]
            nlcd_res = nlcd_src.res[0]
            scale = nlcd_res / naip_res

            n_rows = naip_src.height // PATCH_SIZE
            n_cols = naip_src.width // PATCH_SIZE

            # Muestrear uniformemente
            step = max(1, int(np.sqrt(n_rows * n_cols / max_patches)))

            for i in range(0, n_rows, step):
                for j in range(0, n_cols, step):
                    if len(patches) >= max_patches:
                        break

                    y = i * PATCH_SIZE
                    x = j * PATCH_SIZE

                    window = Window(x, y, PATCH_SIZE, PATCH_SIZE)
                    try:
                        patch = naip_src.read(window=window)
                    except:
                        continue

                    if patch.shape != (4, PATCH_SIZE, PATCH_SIZE):
                        continue
                    if patch.max() == 0:
                        continue

                    # Coordenadas del centro
                    center_x = naip_transform.c + (x + PATCH_SIZE/2) * naip_transform.a
                    center_y = naip_transform.f + (y + PATCH_SIZE/2) * naip_transform.e

                    # Convertir a coordenadas NLCD
                    nlcd_col = int((center_x - nlcd_transform.c) / nlcd_transform.a)
                    nlcd_row = int((center_y - nlcd_transform.f) / nlcd_transform.e)

                    if not (0 <= nlcd_row < nlcd_data.shape[0] and 0 <= nlcd_col < nlcd_data.shape[1]):
                        continue

                    # Ventana NLCD
                    nlcd_h = max(1, int(PATCH_SIZE / scale))
                    r_start = max(0, nlcd_row - nlcd_h // 2)
                    r_end = min(nlcd_data.shape[0], nlcd_row + nlcd_h // 2 + 1)
                    c_start = max(0, nlcd_col - nlcd_h // 2)
                    c_end = min(nlcd_data.shape[1], nlcd_col + nlcd_h // 2 + 1)

                    nlcd_window = nlcd_data[r_start:r_end, c_start:c_end]
                    if nlcd_window.size == 0:
                        continue

                    # Calcular proporciones
                    props = np.zeros(NUM_CLASSES, dtype=np.float32)
                    for c in range(NUM_CLASSES):
                        props[c] = (nlcd_window == c).sum()

                    if props.sum() == 0:
                        continue

                    props = props / props.sum()
                    patches.append(patch[:4].astype(np.float32))
                    proportions.append(props)

                if len(patches) >= max_patches:
                    break

    print(f"  Extraídos: {len(patches)} patches")
    return np.array(patches), np.array(proportions)


def evaluate():
    """Evalúa el modelo en Minneapolis."""
    print("\n" + "="*60)
    print("EVALUACION EN MINNEAPOLIS")
    print("="*60)

    # Verificar archivos
    naip_file = MINNEAPOLIS_DIR / "naip_minneapolis.tif"
    nlcd_file = MINNEAPOLIS_DIR / "nlcd_minneapolis.tif"

    if not naip_file.exists() or not nlcd_file.exists():
        print(f"ERROR: No se encontraron los archivos de Minneapolis")
        print(f"  NAIP: {naip_file.exists()}")
        print(f"  NLCD: {nlcd_file.exists()}")
        return

    # Cargar modelo
    print("\nCargando modelo...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Dispositivo: {device}")

    model = create_dinov2_deepset(
        mode="frozen",
        input_channels=4,
        num_classes=4,
        dinov2_model="dinov2_vitb14"
    )

    if CHECKPOINT.exists():
        checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Checkpoint cargado: {CHECKPOINT.name}")
        print(f"  Mejor R2 (entrenamiento): {checkpoint.get('best_val_r2', 'N/A')}")
    else:
        print(f"  ADVERTENCIA: No se encontro checkpoint, usando modelo sin entrenar")

    model = model.to(device)
    model.eval()

    # Extraer patches
    print("\nExtrayendo patches de Minneapolis...")
    patches, proportions = extract_test_patches(naip_file, nlcd_file, max_patches=2000)

    if len(patches) == 0:
        print("ERROR: No se extrajeron patches")
        return

    # Normalización NAIP (igual que en entrenamiento)
    mean = torch.tensor([128., 128., 128., 128.]).view(1, 4, 1, 1).to(device)
    std = torch.tensor([64., 64., 64., 64.]).view(1, 4, 1, 1).to(device)

    # Inferencia por lotes
    print("\nEjecutando inferencia...")
    batch_size = 32
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch = torch.from_numpy(patches[i:i+batch_size]).to(device)
            batch = (batch - mean) / std
            batch = batch.unsqueeze(1)  # (B, 1, 4, 32, 32)
            mask = torch.ones(batch.shape[0], 1, dtype=torch.bool, device=device)

            preds = model(batch, mask)
            all_preds.append(preds.cpu().numpy())

    predictions = np.concatenate(all_preds)
    targets = proportions

    # Métricas
    print("\n" + "="*60)
    print("RESULTADOS")
    print("="*60)

    # RMSE
    rmse = np.sqrt(((predictions - targets) ** 2).mean())
    print(f"\nRMSE global: {rmse:.4f}")

    # R2 global
    ss_res = ((targets - predictions) ** 2).sum()
    ss_tot = ((targets - targets.mean()) ** 2).sum()
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    print(f"R2 global:   {r2:.4f}")

    # R2 por clase
    print("\nR2 por clase:")
    for c in range(NUM_CLASSES):
        ss_res_c = ((targets[:, c] - predictions[:, c]) ** 2).sum()
        ss_tot_c = ((targets[:, c] - targets[:, c].mean()) ** 2).sum()
        r2_c = 1 - ss_res_c / (ss_tot_c + 1e-8)
        print(f"  {CLASS_NAMES[c]}: {r2_c:.4f}")

    # Distribución de clases en Minneapolis
    print("\nDistribucion de clases en Minneapolis:")
    mean_props = targets.mean(axis=0)
    for c in range(NUM_CLASSES):
        print(f"  {CLASS_NAMES[c]}: {mean_props[c]*100:.1f}%")

    # Comparación
    print("\n" + "="*60)
    print("COMPARACION")
    print("="*60)
    print(f"\nModelo original (solo California): R2 = -4.10")
    print(f"Modelo USA Diverso:                R2 = {r2:.4f}")

    if r2 > 0:
        print(f"\n[OK] El modelo ahora generaliza a Minneapolis!")
        print(f"     Mejora: de R2=-4.10 a R2={r2:.4f}")
    else:
        print(f"\n[!] El modelo aun tiene problemas de generalizacion")


if __name__ == "__main__":
    evaluate()
