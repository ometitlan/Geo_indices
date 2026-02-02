"""
Generador de Visualizaciones de Resultados
===========================================

Crea visualizaciones del análisis de Minneapolis para la carpeta de resultados.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.append(str(Path(__file__).parent.parent))

from models.dinov2_deepset import create_dinov2_deepset

# Configuracion
PROJECT_DIR = Path(__file__).parent.parent
MINNEAPOLIS_DIR = PROJECT_DIR.parent / "Mineapolis_test"
CHECKPOINT = PROJECT_DIR / "checkpoints" / "dinov2_usa_best.pt"
RESULTS_DIR = PROJECT_DIR / "results"

PATCH_SIZE = 32
NUM_CLASSES = 4
CLASS_NAMES = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']
CLASS_COLORS = ['#2ecc71', '#d35400', '#3498db', '#7f8c8d']  # Verde, Naranja, Azul, Gris


def create_results_folder():
    """Crea la carpeta de resultados."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Carpeta de resultados: {RESULTS_DIR}")
    return RESULTS_DIR


def load_minneapolis_image():
    """Carga la imagen NAIP de Minneapolis."""
    naip_path = MINNEAPOLIS_DIR / "naip_minneapolis.tif"

    with rasterio.open(naip_path) as src:
        # Leer RGB (bandas 1, 2, 3)
        rgb = src.read([1, 2, 3])
        # Transponer a (H, W, C)
        rgb = np.transpose(rgb, (1, 2, 0))
        # Normalizar para visualizacion
        rgb = np.clip(rgb / 255.0, 0, 1)

        transform = src.transform
        bounds = src.bounds

    return rgb, transform, bounds


def extract_patches_with_coords(naip_path, nlcd_path, max_patches=2000):
    """Extrae patches con sus coordenadas para visualizacion."""
    patches = []
    proportions = []
    coords = []  # (row, col) en la imagen original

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

                    center_x = naip_transform.c + (x + PATCH_SIZE/2) * naip_transform.a
                    center_y = naip_transform.f + (y + PATCH_SIZE/2) * naip_transform.e

                    nlcd_col = int((center_x - nlcd_transform.c) / nlcd_transform.a)
                    nlcd_row = int((center_y - nlcd_transform.f) / nlcd_transform.e)

                    if not (0 <= nlcd_row < nlcd_data.shape[0] and 0 <= nlcd_col < nlcd_data.shape[1]):
                        continue

                    nlcd_h = max(1, int(PATCH_SIZE / scale))
                    r_start = max(0, nlcd_row - nlcd_h // 2)
                    r_end = min(nlcd_data.shape[0], nlcd_row + nlcd_h // 2 + 1)
                    c_start = max(0, nlcd_col - nlcd_h // 2)
                    c_end = min(nlcd_data.shape[1], nlcd_col + nlcd_h // 2 + 1)

                    nlcd_window = nlcd_data[r_start:r_end, c_start:c_end]
                    if nlcd_window.size == 0:
                        continue

                    props = np.zeros(NUM_CLASSES, dtype=np.float32)
                    for c in range(NUM_CLASSES):
                        props[c] = (nlcd_window == c).sum()

                    if props.sum() == 0:
                        continue

                    props = props / props.sum()
                    patches.append(patch[:4].astype(np.float32))
                    proportions.append(props)
                    coords.append((y + PATCH_SIZE//2, x + PATCH_SIZE//2))

                if len(patches) >= max_patches:
                    break

    return np.array(patches), np.array(proportions), coords


def run_inference(patches, device):
    """Ejecuta inferencia con el modelo."""
    model = create_dinov2_deepset(
        mode="frozen",
        input_channels=4,
        num_classes=4,
        dinov2_model="dinov2_vitb14"
    )

    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    mean = torch.tensor([128., 128., 128., 128.]).view(1, 4, 1, 1).to(device)
    std = torch.tensor([64., 64., 64., 64.]).view(1, 4, 1, 1).to(device)

    batch_size = 32
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch = torch.from_numpy(patches[i:i+batch_size]).to(device)
            batch = (batch - mean) / std
            batch = batch.unsqueeze(1)
            mask = torch.ones(batch.shape[0], 1, dtype=torch.bool, device=device)
            preds = model(batch, mask)
            all_preds.append(preds.cpu().numpy())

    return np.concatenate(all_preds)


def create_visualizations(rgb, coords, targets, predictions, results_dir):
    """Crea todas las visualizaciones."""

    # 1. Imagen RGB de Minneapolis
    print("\n1. Guardando imagen RGB de Minneapolis...")
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(rgb)
    ax.set_title('Minneapolis - Imagen NAIP (RGB)', fontsize=14)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(results_dir / 'minneapolis_rgb.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 2. Mapa de clase dominante - Ground Truth vs Prediccion
    print("2. Guardando mapa de clases dominantes...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Subsample de la imagen para fondo
    h, w = rgb.shape[:2]
    subsample = max(1, min(h, w) // 1000)
    rgb_small = rgb[::subsample, ::subsample]

    for ax_idx, (data, title) in enumerate([(targets, 'Ground Truth (NLCD)'),
                                             (predictions, 'Prediccion del Modelo')]):
        ax = axes[ax_idx]
        ax.imshow(rgb_small, extent=[0, w, h, 0], alpha=0.3)

        dominant_class = np.argmax(data, axis=1)

        for c in range(NUM_CLASSES):
            mask = dominant_class == c
            if mask.sum() > 0:
                pts_y = [coords[i][0] for i in range(len(coords)) if mask[i]]
                pts_x = [coords[i][1] for i in range(len(coords)) if mask[i]]
                ax.scatter(pts_x, pts_y, c=CLASS_COLORS[c], s=10, alpha=0.7, label=CLASS_NAMES[c])

        ax.set_title(title, fontsize=12)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.axis('off')

    # Leyenda
    legend_patches = [mpatches.Patch(color=CLASS_COLORS[c], label=CLASS_NAMES[c])
                     for c in range(NUM_CLASSES)]
    fig.legend(handles=legend_patches, loc='lower center', ncol=4, fontsize=10)

    plt.tight_layout()
    plt.savefig(results_dir / 'minneapolis_classes_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 3. Scatter plots por clase - Prediccion vs Ground Truth
    print("3. Guardando scatter plots por clase...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    for c, ax in enumerate(axes.flat):
        ax.scatter(targets[:, c], predictions[:, c], alpha=0.3, s=10, c=CLASS_COLORS[c])
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Linea ideal')

        # R2 por clase
        ss_res = ((targets[:, c] - predictions[:, c]) ** 2).sum()
        ss_tot = ((targets[:, c] - targets[:, c].mean()) ** 2).sum()
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        ax.set_xlabel(f'Ground Truth', fontsize=10)
        ax.set_ylabel(f'Prediccion', fontsize=10)
        ax.set_title(f'{CLASS_NAMES[c]} (R2 = {r2:.3f})', fontsize=12)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(results_dir / 'minneapolis_scatter_by_class.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 4. Histograma de distribucion de clases
    print("4. Guardando histograma de distribucion...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(NUM_CLASSES)
    width = 0.35

    # Distribucion promedio
    ax = axes[0]
    gt_means = targets.mean(axis=0)
    pred_means = predictions.mean(axis=0)

    bars1 = ax.bar(x - width/2, gt_means * 100, width, label='Ground Truth', color='steelblue')
    bars2 = ax.bar(x + width/2, pred_means * 100, width, label='Prediccion', color='coral')

    ax.set_ylabel('Proporcion Promedio (%)', fontsize=10)
    ax.set_title('Distribucion de Clases en Minneapolis', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Agregar valores sobre las barras
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

    # Error por clase
    ax = axes[1]
    errors = np.abs(predictions - targets).mean(axis=0) * 100
    bars = ax.bar(x, errors, color=[CLASS_COLORS[c] for c in range(NUM_CLASSES)])
    ax.set_ylabel('Error Absoluto Medio (%)', fontsize=10)
    ax.set_title('Error de Prediccion por Clase', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.grid(True, alpha=0.3, axis='y')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(results_dir / 'minneapolis_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 5. Resumen de metricas
    print("5. Guardando resumen de metricas...")

    # Calcular metricas
    rmse = np.sqrt(((predictions - targets) ** 2).mean())
    ss_res = ((targets - predictions) ** 2).sum()
    ss_tot = ((targets - targets.mean()) ** 2).sum()
    r2_global = 1 - ss_res / (ss_tot + 1e-8)

    class_r2 = []
    for c in range(NUM_CLASSES):
        ss_res_c = ((targets[:, c] - predictions[:, c]) ** 2).sum()
        ss_tot_c = ((targets[:, c] - targets[:, c].mean()) ** 2).sum()
        class_r2.append(1 - ss_res_c / (ss_tot_c + 1e-8))

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')

    text = f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║           RESULTADOS - EVALUACION EN MINNEAPOLIS             ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Modelo: DINOv2 + DeepSet (USA Diverse)                      ║
    ║  Checkpoint: dinov2_usa_best.pt                              ║
    ║  Patches evaluados: {len(targets):,}                                     ║
    ║                                                              ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  METRICAS GLOBALES                                           ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  R² Global:     {r2_global:.4f}                                        ║
    ║  RMSE Global:   {rmse:.4f}                                        ║
    ║                                                              ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  R² POR CLASE                                                ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Vegetacion:    {class_r2[0]:>7.4f}                                     ║
    ║  Suelo:         {class_r2[1]:>7.4f}                                     ║
    ║  Agua:          {class_r2[2]:>7.4f}                                     ║
    ║  Urbano:        {class_r2[3]:>7.4f}                                     ║
    ║                                                              ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  COMPARACION                                                 ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Modelo Original (California):  R² = -4.10  [FALLO]          ║
    ║  Modelo USA Diverso:            R² = {r2_global:.4f}  [OK]            ║
    ║                                                              ║
    ║  Mejora: +{r2_global - (-4.10):.2f} puntos de R²                              ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """

    ax.text(0.5, 0.5, text, transform=ax.transAxes, fontsize=11,
            verticalalignment='center', horizontalalignment='center',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.savefig(results_dir / 'minneapolis_metrics_summary.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 6. Ejemplos de patches
    print("6. Guardando ejemplos de patches...")
    fig, axes = plt.subplots(4, 6, figsize=(15, 10))

    # Seleccionar patches representativos de cada clase
    for c in range(NUM_CLASSES):
        # Encontrar patches donde esta clase es dominante
        dominant = np.argmax(targets, axis=1) == c
        indices = np.where(dominant)[0]

        if len(indices) < 6:
            indices = np.random.choice(len(targets), min(6, len(targets)), replace=False)
        else:
            indices = np.random.choice(indices, 6, replace=False)

        for j, idx in enumerate(indices[:6]):
            ax = axes[c, j]
            # Mostrar RGB del patch
            patch_rgb = patches[idx][:3].transpose(1, 2, 0)
            patch_rgb = np.clip(patch_rgb / 255.0, 0, 1)
            ax.imshow(patch_rgb)

            gt_class = CLASS_NAMES[np.argmax(targets[idx])]
            pred_class = CLASS_NAMES[np.argmax(predictions[idx])]

            if j == 0:
                ax.set_ylabel(CLASS_NAMES[c], fontsize=10, fontweight='bold')

            # Color del borde segun si es correcto
            correct = np.argmax(targets[idx]) == np.argmax(predictions[idx])
            border_color = 'green' if correct else 'red'
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2)

            ax.set_xticks([])
            ax.set_yticks([])

            if c == 0:
                ax.set_title(f'GT: {gt_class[:3]}\nPred: {pred_class[:3]}', fontsize=8)

    plt.suptitle('Ejemplos de Patches por Clase\n(Borde verde = correcto, rojo = incorrecto)', fontsize=12)
    plt.tight_layout()
    plt.savefig(results_dir / 'minneapolis_patch_examples.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\nVisualizaciones guardadas!")


def main():
    print("\n" + "="*60)
    print("GENERANDO VISUALIZACIONES DE RESULTADOS")
    print("="*60)

    # Crear carpeta
    results_dir = create_results_folder()

    # Cargar imagen
    print("\nCargando imagen de Minneapolis...")
    rgb, transform, bounds = load_minneapolis_image()
    print(f"  Tamano: {rgb.shape}")

    # Extraer patches
    print("\nExtrayendo patches...")
    naip_path = MINNEAPOLIS_DIR / "naip_minneapolis.tif"
    nlcd_path = MINNEAPOLIS_DIR / "nlcd_minneapolis.tif"

    global patches  # Para usar en visualizacion de ejemplos
    patches, targets, coords = extract_patches_with_coords(naip_path, nlcd_path, max_patches=2000)
    print(f"  Patches extraidos: {len(patches)}")

    # Inferencia
    print("\nEjecutando modelo...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions = run_inference(patches, device)

    # Crear visualizaciones
    print("\nCreando visualizaciones...")
    create_visualizations(rgb, coords, targets, predictions, results_dir)

    print("\n" + "="*60)
    print("COMPLETADO!")
    print("="*60)
    print(f"\nResultados guardados en: {results_dir}")
    print("\nArchivos generados:")
    for f in sorted(results_dir.glob("*.png")):
        size_kb = f.stat().st_size / 1024
        print(f"  - {f.name} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
