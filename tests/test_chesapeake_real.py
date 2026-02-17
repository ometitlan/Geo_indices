"""
Test con Datos Reales - Chesapeake Bay, Maryland
=================================================

Evalua el modelo DINOv2+DeepSet entrenado en USA diverse (NAIP)
sobre una region geograficamente independiente (Chesapeake Bay).

Proceso:
  1. Carga modelo DINOv2DeepSet desde checkpoint (dinov2_usa_best.pt)
  2. Extrae parches 32x32 de NAIP Chesapeake
  3. Calcula proporciones ground truth desde NLCD
  4. Predice proporciones por region (agrupando parches)
  5. Genera metricas y graficas de evaluacion

Uso:
    python tests/test_chesapeake_real.py

Archivos necesarios en TESTEADOR/:
    - naip_chesapeake_test.tif
    - nlcd_chesapeake_test.tif
"""

import sys
import os
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.transform import rowcol
except ImportError:
    print("ERROR: rasterio es necesario. Instalar con: pip install rasterio")
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("matplotlib no disponible. Solo metricas numericas.")

from utils.metrics import compute_r2, compute_rmse, compute_mae

# ============================================================================
# Configuracion
# ============================================================================

CONFIG = {
    # Rutas
    'test_dir': r'C:\Users\Leonardo\Downloads\TESTEADOR',
    'naip_file': 'naip_chesapeake_test.tif',
    'nlcd_file': 'nlcd_chesapeake_test.tif',
    'checkpoint': 'checkpoints/dinov2_usa_best.pt',
    'output_dir': 'results_chesapeake',

    # Procesamiento
    'patch_size': 32,           # Tamano de parche NAIP (32x32 px a 1m = 32m)
    'cell_size': 480,           # Tamano de celda en px NAIP (480m region)
    'patches_per_cell': 16,     # Parches aleatorios por celda
    'nlcd_resolution': 30,      # Resolucion NLCD en metros
    'naip_resolution': 1,       # Resolucion NAIP en metros

    # Modelo
    'batch_size': 16,           # Parches por batch para inferencia
    'num_classes': 4,
    'class_names': ['Vegetacion', 'Suelo', 'Agua', 'Urbano'],
    'class_colors': ['#2E7D32', '#8B4513', '#1565C0', '#616161'],

    # Seed
    'seed': 42,
}


# ============================================================================
# 1. Carga del modelo
# ============================================================================

def cargar_modelo(checkpoint_path, device):
    """Carga DINOv2DeepSet desde checkpoint."""
    print(f"\n  Cargando modelo desde: {checkpoint_path}")

    from models.dinov2_deepset import DINOv2DeepSet

    # Crear modelo con misma configuracion que entrenamiento
    model = DINOv2DeepSet(
        dinov2_model="dinov2_vitb14",
        freeze_backbone=True,
        input_channels=4,        # NAIP: R, G, B, NIR
        feature_dim=768,
        hidden_dims=[384, 192],  # feature_dim//2, feature_dim//4
        num_classes=4,
        aggregation="mean",
        dropout=0.3
    )

    # Cargar pesos
    ck = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    model.to(device)
    model.eval()

    best_r2 = ck.get('best_val_r2', 'N/A')
    epoch = ck.get('epoch', 'N/A')
    print(f"  Checkpoint: epoch {epoch}, val R2 = {best_r2:.4f}")

    return model


# ============================================================================
# 2. Procesamiento de datos
# ============================================================================

def extraer_celdas(config):
    """
    Divide NAIP en celdas, extrae parches y calcula proporciones NLCD.

    Cada celda de 480x480 NAIP (480m) contiene 16x16 NLCD pixeles.
    Se extraen 16 parches aleatorios de 32x32 por celda.
    La proporcion ground truth se calcula desde NLCD.

    Returns:
        patches_list: lista de arrays (n_patches, 4, 32, 32)
        proportions_list: lista de arrays (4,)
        cell_coords: lista de (row, col) en la grilla
    """
    naip_path = os.path.join(config['test_dir'], config['naip_file'])
    nlcd_path = os.path.join(config['test_dir'], config['nlcd_file'])

    np.random.seed(config['seed'])

    patches_list = []
    proportions_list = []
    cell_coords = []

    with rasterio.open(naip_path) as naip_src, rasterio.open(nlcd_path) as nlcd_src:
        naip_h, naip_w = naip_src.height, naip_src.width
        print(f"  NAIP: {naip_w}x{naip_h} px, {naip_src.count} bandas")
        print(f"  NLCD: {nlcd_src.width}x{nlcd_src.height} px")

        cell_size = config['cell_size']
        patch_size = config['patch_size']
        n_patches = config['patches_per_cell']

        n_rows = (naip_h - cell_size) // cell_size + 1
        n_cols = (naip_w - cell_size) // cell_size + 1
        print(f"  Grilla: {n_rows}x{n_cols} = {n_rows * n_cols} celdas")

        total_valid = 0
        total_skipped = 0

        for i in range(n_rows):
            for j in range(n_cols):
                y0 = i * cell_size
                x0 = j * cell_size

                # --- Leer parches NAIP ---
                # Extraer parches aleatorios de la celda
                cell_patches = []
                for _ in range(n_patches):
                    py = y0 + np.random.randint(0, cell_size - patch_size)
                    px = x0 + np.random.randint(0, cell_size - patch_size)
                    window = Window(px, py, patch_size, patch_size)
                    patch = naip_src.read(window=window)  # (4, 32, 32)

                    # Saltar parches con valores nulos
                    if patch.max() == 0:
                        continue
                    cell_patches.append(patch.astype(np.float32))

                if len(cell_patches) < 4:
                    total_skipped += 1
                    continue

                # --- Calcular proporciones NLCD ---
                # Coordenadas geograficas de la celda NAIP
                naip_transform = naip_src.transform
                x_geo_min = naip_transform.c + x0 * naip_transform.a
                y_geo_max = naip_transform.f + y0 * naip_transform.e
                x_geo_max = x_geo_min + cell_size * naip_transform.a
                y_geo_min = y_geo_max + cell_size * naip_transform.e

                # Convertir a pixeles NLCD
                nlcd_transform = nlcd_src.transform
                nlcd_row_min, nlcd_col_min = nlcd_src.index(x_geo_min, y_geo_max)
                nlcd_row_max, nlcd_col_max = nlcd_src.index(x_geo_max, y_geo_min)

                # Asegurar limites validos
                nlcd_row_min = max(0, nlcd_row_min)
                nlcd_col_min = max(0, nlcd_col_min)
                nlcd_row_max = min(nlcd_src.height, nlcd_row_max)
                nlcd_col_max = min(nlcd_src.width, nlcd_col_max)

                nlcd_h = nlcd_row_max - nlcd_row_min
                nlcd_w = nlcd_col_max - nlcd_col_min

                if nlcd_h < 2 or nlcd_w < 2:
                    total_skipped += 1
                    continue

                nlcd_window = Window(nlcd_col_min, nlcd_row_min, nlcd_w, nlcd_h)
                nlcd_data = nlcd_src.read(1, window=nlcd_window)

                # Calcular proporciones
                total_pixels = nlcd_data.size
                if total_pixels == 0:
                    total_skipped += 1
                    continue

                props = np.zeros(4, dtype=np.float32)
                for c in range(4):
                    props[c] = (nlcd_data == c).sum() / total_pixels

                # Saltar celdas donde las proporciones no suman ~1
                if props.sum() < 0.5:
                    total_skipped += 1
                    continue

                # Renormalizar
                props = props / props.sum()

                patches_list.append(np.stack(cell_patches))
                proportions_list.append(props)
                cell_coords.append((i, j))
                total_valid += 1

            if (i + 1) % 5 == 0:
                print(f"    Fila {i+1}/{n_rows}: {total_valid} celdas validas, "
                      f"{total_skipped} descartadas")

    print(f"\n  Total celdas validas: {total_valid}")
    print(f"  Total descartadas: {total_skipped}")

    return patches_list, proportions_list, cell_coords


# ============================================================================
# 3. Inferencia
# ============================================================================

def predecir(model, patches_list, config, device):
    """
    Predice proporciones para cada celda.

    Para cada celda, predice cada parche individualmente
    y promedia las predicciones (consistente con entrenamiento
    que uso parches individuales como bags de 1).

    Returns:
        predictions: array (n_celdas, 4) con proporciones predichas
    """
    model.eval()
    predictions = []
    batch_size = config['batch_size']

    print(f"\n  Ejecutando inferencia ({len(patches_list)} celdas)...")

    with torch.no_grad():
        for idx, cell_patches in enumerate(patches_list):
            n = cell_patches.shape[0]
            cell_preds = []

            # Procesar parches en batches
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = cell_patches[start:end]  # (bs, 4, 32, 32)

                # Formato: (bs, 1, 4, 32, 32) - cada parche es un bag de 1
                batch_tensor = torch.from_numpy(batch).unsqueeze(1).to(device)
                mask = torch.ones(batch_tensor.shape[0], 1,
                                  dtype=torch.bool, device=device)

                preds = model(batch_tensor, mask)  # (bs, 4)
                cell_preds.append(preds.cpu().numpy())

            # Promediar predicciones de todos los parches de la celda
            cell_preds = np.vstack(cell_preds)
            avg_pred = cell_preds.mean(axis=0)

            # Renormalizar para que sumen 1
            avg_pred = avg_pred / avg_pred.sum()
            predictions.append(avg_pred)

            if (idx + 1) % 50 == 0:
                print(f"    Celda {idx+1}/{len(patches_list)}")

    return np.array(predictions)


# ============================================================================
# 4. Metricas
# ============================================================================

def calcular_metricas(y_pred, y_true, class_names):
    """Calcula metricas globales y por clase."""
    resultados = {}

    # Globales
    resultados['global'] = {
        'r2': compute_r2(y_pred, y_true),
        'rmse': compute_rmse(y_pred, y_true),
        'mae': compute_mae(y_pred, y_true),
    }

    # Por clase
    for i, name in enumerate(class_names):
        pred_c = y_pred[:, i]
        true_c = y_true[:, i]

        # Evitar Pearson con varianza cero
        if true_c.std() < 1e-6 or pred_c.std() < 1e-6:
            pearson_r, pearson_p = 0.0, 1.0
            slope, intercept, std_err = 0.0, 0.0, 0.0
        else:
            pearson_r, pearson_p = stats.pearsonr(true_c, pred_c)
            slope, intercept, _, _, std_err = stats.linregress(true_c, pred_c)

        resultados[name] = {
            'r2': compute_r2(pred_c, true_c),
            'rmse': compute_rmse(pred_c, true_c),
            'mae': compute_mae(pred_c, true_c),
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'slope': slope,
            'intercept': intercept,
            'std_err': std_err,
            'mean_true': true_c.mean(),
            'mean_pred': pred_c.mean(),
        }

    return resultados


def imprimir_metricas(resultados, class_names):
    """Imprime metricas de forma legible."""
    print("\n" + "=" * 74)
    print("  RESULTADOS - TEST CHESAPEAKE BAY (DATOS REALES)")
    print("=" * 74)

    g = resultados['global']
    print(f"\n  METRICAS GLOBALES")
    print(f"  {'-' * 40}")
    print(f"  R2 Score:     {g['r2']:.4f}")
    print(f"  RMSE:         {g['rmse']:.4f}")
    print(f"  MAE:          {g['mae']:.4f}")

    print(f"\n  METRICAS POR CLASE")
    print(f"  {'-' * 70}")
    print(f"  {'Clase':<14} {'R2':>8} {'RMSE':>8} {'MAE':>8} "
          f"{'Pearson':>8} {'Mean GT':>8} {'Mean Pr':>8}")
    print(f"  {'-' * 70}")

    for name in class_names:
        m = resultados[name]
        print(f"  {name:<14} {m['r2']:>8.4f} {m['rmse']:>8.4f} {m['mae']:>8.4f} "
              f"{m['pearson_r']:>8.4f} {m['mean_true']:>8.3f} {m['mean_pred']:>8.3f}")

    print(f"  {'-' * 70}")

    print(f"\n  LINEAS DE TENDENCIA (y = slope * x + intercept)")
    print(f"  {'-' * 50}")
    for name in class_names:
        m = resultados[name]
        print(f"  {name:<14} y = {m['slope']:.4f}x + {m['intercept']:.4f}")

    print("=" * 74)


# ============================================================================
# 5. Graficas
# ============================================================================

def generar_graficas_dispersion(y_pred, y_true, resultados, config, output_dir):
    """Graficas de dispersion por clase con linea de tendencia."""
    if not HAS_MATPLOTLIB:
        return

    class_names = config['class_names']
    colors = config['class_colors']

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        m = resultados[name]
        pred_c = y_pred[:, i]
        true_c = y_true[:, i]

        ax.scatter(true_c, pred_c, alpha=0.4, s=25, color=color, edgecolors='none')

        lim = [0, max(true_c.max(), pred_c.max()) * 1.05]
        ax.plot(lim, lim, 'k--', alpha=0.3, linewidth=1, label='Ideal (y=x)')

        if true_c.std() > 1e-6:
            x_trend = np.linspace(true_c.min(), true_c.max(), 100)
            y_trend = m['slope'] * x_trend + m['intercept']
            ax.plot(x_trend, y_trend, color='red', linewidth=2, alpha=0.8,
                    label=f'Tendencia (y={m["slope"]:.3f}x+{m["intercept"]:.3f})')

        ax.set_xlabel('Proporcion Real (NLCD)', fontsize=11)
        ax.set_ylabel('Proporcion Predicha', fontsize=11)
        ax.set_title(f'{name}', fontsize=14, fontweight='bold', color=color)

        textstr = (f'R2 = {m["r2"]:.4f}\n'
                   f'Pearson r = {m["pearson_r"]:.4f}\n'
                   f'RMSE = {m["rmse"]:.4f}\n'
                   f'MAE = {m["mae"]:.4f}\n'
                   f'n = {len(true_c)}')
        props = dict(boxstyle='round,pad=0.5', facecolor='white',
                     alpha=0.8, edgecolor='gray')
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=props)

        ax.legend(loc='lower right', fontsize=8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)

    plt.suptitle('Test Chesapeake Bay: Proporcion Real vs Predicha',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = os.path.join(output_dir, 'chesapeake_dispersion.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Grafica: {path}")


def generar_grafica_residuos(y_pred, y_true, config, output_dir):
    """Graficas de residuos por clase."""
    if not HAS_MATPLOTLIB:
        return

    class_names = config['class_names']
    colors = config['class_colors']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        residuos = y_pred[:, i] - y_true[:, i]
        rmse = compute_rmse(y_pred[:, i], y_true[:, i])

        ax.scatter(y_true[:, i], residuos, alpha=0.4, s=15,
                   color=color, edgecolors='none')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        ax.axhline(y=rmse, color='red', linestyle='--', linewidth=0.8,
                   alpha=0.5, label=f'+RMSE ({rmse:.3f})')
        ax.axhline(y=-rmse, color='red', linestyle='--', linewidth=0.8,
                   alpha=0.5, label=f'-RMSE')

        ax.set_xlabel('Proporcion Real (NLCD)', fontsize=11)
        ax.set_ylabel('Residuo (Pred - Real)', fontsize=11)
        ax.set_title(f'{name}', fontsize=13, fontweight='bold', color=color)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    plt.suptitle('Test Chesapeake: Residuos por Clase',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = os.path.join(output_dir, 'chesapeake_residuos.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Grafica: {path}")


def generar_mapa_proporciones(y_pred, y_true, cell_coords, config, output_dir):
    """Genera mapa espacial de proporciones predichas vs reales."""
    if not HAS_MATPLOTLIB:
        return

    class_names = config['class_names']

    # Reconstruir grilla
    rows = [c[0] for c in cell_coords]
    cols = [c[1] for c in cell_coords]
    max_r, max_c = max(rows) + 1, max(cols) + 1

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    for i, name in enumerate(class_names):
        # Ground truth
        gt_map = np.full((max_r, max_c), np.nan)
        pred_map = np.full((max_r, max_c), np.nan)

        for idx, (r, c) in enumerate(cell_coords):
            gt_map[r, c] = y_true[idx, i]
            pred_map[r, c] = y_pred[idx, i]

        cmaps = ['Greens', 'YlOrBr', 'Blues', 'Greys']
        vmax = max(np.nanmax(gt_map), np.nanmax(pred_map))

        im1 = axes[0, i].imshow(gt_map, cmap=cmaps[i], vmin=0, vmax=max(vmax, 0.01))
        axes[0, i].set_title(f'{name}\n(NLCD Real)', fontsize=11, fontweight='bold')
        axes[0, i].axis('off')
        plt.colorbar(im1, ax=axes[0, i], fraction=0.046, pad=0.04)

        im2 = axes[1, i].imshow(pred_map, cmap=cmaps[i], vmin=0, vmax=max(vmax, 0.01))
        axes[1, i].set_title(f'{name}\n(Prediccion)', fontsize=11, fontweight='bold')
        axes[1, i].axis('off')
        plt.colorbar(im2, ax=axes[1, i], fraction=0.046, pad=0.04)

    plt.suptitle('Chesapeake Bay: Mapa de Proporciones (Real vs Prediccion)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = os.path.join(output_dir, 'chesapeake_mapa.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Grafica: {path}")


def generar_grafica_resumen(resultados, config, output_dir):
    """Barras resumen de metricas por clase."""
    if not HAS_MATPLOTLIB:
        return

    class_names = config['class_names']
    colors = config['class_colors']

    metricas = ['r2', 'pearson_r', 'rmse', 'mae']
    titulos = ['R2 Score', 'Pearson r', 'RMSE', 'MAE']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (metrica, titulo) in enumerate(zip(metricas, titulos)):
        ax = axes[idx]
        valores = [resultados[name][metrica] for name in class_names]

        bars = ax.bar(class_names, valores, color=colors, alpha=0.8,
                      edgecolor='white', linewidth=1.5)

        for bar, val in zip(bars, valores):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom',
                    fontsize=10, fontweight='bold')

        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.set_ylabel(titulo, fontsize=11)
        ax.grid(True, axis='y', alpha=0.3)

        if metrica in ['r2', 'pearson_r']:
            ax.set_ylim(0, 1.15)
        else:
            ax.set_ylim(0, max(valores) * 1.3 if max(valores) > 0 else 1)

    plt.suptitle('Test Chesapeake: Resumen de Metricas',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = os.path.join(output_dir, 'chesapeake_resumen.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Grafica: {path}")


# ============================================================================
# 6. Guardar resultados
# ============================================================================

def guardar_resultados(resultados, y_pred, y_true, cell_coords, config, output_dir):
    """Guarda metricas y predicciones en archivos."""

    # Metricas en texto
    metricas_path = os.path.join(output_dir, 'chesapeake_metricas.txt')
    with open(metricas_path, 'w', encoding='utf-8') as f:
        f.write("HACK Spectral Unmixing - Test Chesapeake Bay (Datos Reales)\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Region: Chesapeake Bay, Maryland\n")
        f.write(f"Datos: NAIP 4-band + NLCD 2021\n")
        f.write(f"Modelo: DINOv2+DeepSet (dinov2_usa_best.pt)\n")
        f.write(f"Celdas evaluadas: {len(y_true)}\n")
        f.write(f"Tamano celda: {config['cell_size']}m\n")
        f.write(f"Parches por celda: {config['patches_per_cell']}\n\n")

        g = resultados['global']
        f.write("METRICAS GLOBALES\n")
        f.write(f"  R2:   {g['r2']:.4f}\n")
        f.write(f"  RMSE: {g['rmse']:.4f}\n")
        f.write(f"  MAE:  {g['mae']:.4f}\n\n")

        f.write("METRICAS POR CLASE\n")
        f.write(f"{'Clase':<14} {'R2':>8} {'RMSE':>8} {'MAE':>8} "
                f"{'Pearson':>8} {'Mean GT':>8} {'Mean Pr':>8}\n")
        f.write("-" * 68 + "\n")
        for name in config['class_names']:
            m = resultados[name]
            f.write(f"{name:<14} {m['r2']:>8.4f} {m['rmse']:>8.4f} "
                    f"{m['mae']:>8.4f} {m['pearson_r']:>8.4f} "
                    f"{m['mean_true']:>8.3f} {m['mean_pred']:>8.3f}\n")

        f.write(f"\nLINEAS DE TENDENCIA\n")
        for name in config['class_names']:
            m = resultados[name]
            f.write(f"  {name}: y = {m['slope']:.4f}x + {m['intercept']:.4f}\n")

    print(f"  Metricas: {metricas_path}")

    # Predicciones
    npz_path = os.path.join(output_dir, 'chesapeake_predicciones.npz')
    np.savez(npz_path,
             y_pred=y_pred,
             y_true=y_true,
             cell_coords=np.array(cell_coords))
    print(f"  Predicciones: {npz_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 74)
    print("  TEST CON DATOS REALES - CHESAPEAKE BAY, MARYLAND")
    print("  Modelo: DINOv2+DeepSet (entrenado en USA diverse)")
    print("=" * 74)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Dispositivo: {device}")

    # Directorio de salida
    base_dir = Path(__file__).parent.parent
    output_dir = os.path.join(base_dir, CONFIG['output_dir'])
    os.makedirs(output_dir, exist_ok=True)
    print(f"  Resultados en: {output_dir}")

    # Verificar archivos
    naip_path = os.path.join(CONFIG['test_dir'], CONFIG['naip_file'])
    nlcd_path = os.path.join(CONFIG['test_dir'], CONFIG['nlcd_file'])
    ck_path = os.path.join(base_dir, CONFIG['checkpoint'])

    for path, desc in [(naip_path, 'NAIP'), (nlcd_path, 'NLCD'), (ck_path, 'Checkpoint')]:
        if not os.path.exists(path):
            print(f"\n  ERROR: {desc} no encontrado: {path}")
            return
        size_mb = os.path.getsize(path) / (1024*1024)
        print(f"  {desc}: {path} ({size_mb:.1f} MB)")

    # -------------------------------------------------
    # 1. Cargar modelo
    # -------------------------------------------------
    model = cargar_modelo(ck_path, device)

    # -------------------------------------------------
    # 2. Extraer celdas (parches + ground truth)
    # -------------------------------------------------
    print(f"\n  Procesando imagen NAIP + NLCD...")
    patches_list, proportions_list, cell_coords = extraer_celdas(CONFIG)

    if len(patches_list) == 0:
        print("\n  ERROR: No se extrajeron celdas validas")
        return

    y_true = np.array(proportions_list)
    print(f"\n  Celdas para evaluacion: {len(y_true)}")
    print(f"  Distribucion ground truth (medias):")
    for i, name in enumerate(CONFIG['class_names']):
        print(f"    {name:<14}: {y_true[:, i].mean():.3f} "
              f"(min={y_true[:, i].min():.3f}, max={y_true[:, i].max():.3f})")

    # -------------------------------------------------
    # 3. Inferencia
    # -------------------------------------------------
    y_pred = predecir(model, patches_list, CONFIG, device)

    print(f"\n  Predicciones (medias):")
    for i, name in enumerate(CONFIG['class_names']):
        print(f"    {name:<14}: {y_pred[:, i].mean():.3f}")

    # -------------------------------------------------
    # 4. Metricas
    # -------------------------------------------------
    resultados = calcular_metricas(y_pred, y_true, CONFIG['class_names'])
    imprimir_metricas(resultados, CONFIG['class_names'])

    # -------------------------------------------------
    # 5. Graficas
    # -------------------------------------------------
    print("\n  Generando graficas...")
    generar_graficas_dispersion(y_pred, y_true, resultados, CONFIG, output_dir)
    generar_grafica_residuos(y_pred, y_true, CONFIG, output_dir)
    generar_mapa_proporciones(y_pred, y_true, cell_coords, CONFIG, output_dir)
    generar_grafica_resumen(resultados, CONFIG, output_dir)

    # -------------------------------------------------
    # 6. Guardar
    # -------------------------------------------------
    print("\n  Guardando resultados...")
    guardar_resultados(resultados, y_pred, y_true, cell_coords, CONFIG, output_dir)

    # -------------------------------------------------
    # Resumen final
    # -------------------------------------------------
    print("\n" + "=" * 74)
    print("  TEST CHESAPEAKE COMPLETADO")
    print("=" * 74)
    print(f"\n  Archivos en: {output_dir}/")
    print(f"    - chesapeake_dispersion.png   (scatter plots por clase)")
    print(f"    - chesapeake_residuos.png     (analisis de residuos)")
    print(f"    - chesapeake_mapa.png         (mapa espacial pred vs real)")
    print(f"    - chesapeake_resumen.png      (barras de metricas)")
    print(f"    - chesapeake_metricas.txt     (reporte numerico)")
    print(f"    - chesapeake_predicciones.npz (datos crudos)")
    print(f"\n  R2 global: {resultados['global']['r2']:.4f}")
    print(f"  (vs R2 validacion entrenamiento: 0.8417)")
    print("=" * 74)


if __name__ == '__main__':
    main()
