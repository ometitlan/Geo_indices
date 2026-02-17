# Evaluacion completa del modelo DINOv2+DeepSet v3 en test independiente
# Test: New Orleans / Delta Mississippi (NO esta en train ni val)
# Salida: E:\Resultados

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast
from pathlib import Path
from scipy import stats as scipy_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.dinov2_deepset import DINOv2DeepSet

# ============================================================================
# Configuracion
# ============================================================================

CONFIG = {
    'checkpoint_path': r'E:\nuevoscheckpoints\dinov2_v3_best.pt',
    'data_dir': r'E:\Nuevos datos procesados',
    'output_dir': r'E:\Resultados',

    # Modelo
    'dinov2_model': 'dinov2_vitb14',
    'freeze_backbone': True,
    'input_channels': 4,
    'feature_dim': 768,
    'hidden_dims': [384, 192],
    'num_classes': 4,
    'aggregation': 'mean',
    'dropout': 0.3,

    'batch_size': 16,
    'class_names': ['Vegetacion', 'Suelo', 'Agua', 'Urbano'],
    'class_colors': ['#228B22', '#8B4513', '#1E90FF', '#808080'],
}


# ============================================================================
# Dataset
# ============================================================================

class PatchDataset(Dataset):
    def __init__(self, patches_path, proportions_path):
        self.patches = np.load(patches_path, mmap_mode='r')
        self.proportions = np.load(proportions_path)
        print(f"  Loaded {len(self.patches)} samples, shape={self.patches.shape}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = torch.from_numpy(self.patches[idx].copy()).float().unsqueeze(0)
        props = torch.from_numpy(self.proportions[idx].copy()).float()
        mask = torch.ones(1, dtype=torch.bool)
        return patch, props, mask


# ============================================================================
# Funciones de evaluacion
# ============================================================================

def predecir(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for patches, targets, masks in loader:
            patches, masks = patches.to(device), masks.to(device)
            with autocast('cuda'):
                preds = model(patches, masks)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.numpy())
    return np.vstack(all_preds), np.vstack(all_targets)


def calcular_metricas(y_pred, y_true, class_names):
    """Calcula metricas globales y por clase."""
    metricas = {}

    # --- Globales ---
    ss_res = ((y_pred - y_true) ** 2).sum()
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum()
    r2_global = 1 - ss_res / (ss_tot + 1e-8)
    rmse_global = np.sqrt(((y_pred - y_true) ** 2).mean())
    mae_global = np.abs(y_pred - y_true).mean()

    # Pearson global (aplanado)
    pearson_global, pval_global = scipy_stats.pearsonr(y_pred.ravel(), y_true.ravel())

    metricas['global'] = {
        'R2': float(r2_global),
        'RMSE': float(rmse_global),
        'MAE': float(mae_global),
        'Pearson_r': float(pearson_global),
        'Pearson_pvalue': float(pval_global),
        'n_samples': int(len(y_pred)),
    }

    # --- Por clase ---
    metricas['por_clase'] = {}
    for i, name in enumerate(class_names):
        pc, tc = y_pred[:, i], y_true[:, i]
        sr = ((pc - tc) ** 2).sum()
        st = ((tc - tc.mean()) ** 2).sum()
        r2_c = 1 - sr / (st + 1e-8)
        rmse_c = np.sqrt(((pc - tc) ** 2).mean())
        mae_c = np.abs(pc - tc).mean()
        pearson_c, pval_c = scipy_stats.pearsonr(pc, tc)

        # Bias (sesgo medio)
        bias_c = (pc - tc).mean()

        # Error percentil 90
        errors_c = np.abs(pc - tc)
        p90_c = np.percentile(errors_c, 90)
        p95_c = np.percentile(errors_c, 95)

        # Proporcion con error < 0.05, < 0.10, < 0.20
        pct_005 = (errors_c < 0.05).mean() * 100
        pct_010 = (errors_c < 0.10).mean() * 100
        pct_020 = (errors_c < 0.20).mean() * 100

        metricas['por_clase'][name] = {
            'R2': float(r2_c),
            'RMSE': float(rmse_c),
            'MAE': float(mae_c),
            'Pearson_r': float(pearson_c),
            'Pearson_pvalue': float(pval_c),
            'Bias': float(bias_c),
            'Error_P90': float(p90_c),
            'Error_P95': float(p95_c),
            'Pct_error_lt_005': float(pct_005),
            'Pct_error_lt_010': float(pct_010),
            'Pct_error_lt_020': float(pct_020),
            'Mean_pred': float(pc.mean()),
            'Mean_true': float(tc.mean()),
            'Std_pred': float(pc.std()),
            'Std_true': float(tc.std()),
        }

    return metricas


# ============================================================================
# Graficas
# ============================================================================

def plot_scatter_por_clase(y_pred, y_true, class_names, colors, output_dir):
    """Scatter plot pred vs true por clase con linea ideal y regresion."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        pc, tc = y_pred[:, i], y_true[:, i]

        ax.scatter(tc, pc, alpha=0.08, s=8, color=color, rasterized=True)
        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Ideal')

        # Regresion lineal
        slope, intercept, r_val, _, _ = scipy_stats.linregress(tc, pc)
        x_fit = np.linspace(0, max(tc.max(), 1), 100)
        ax.plot(x_fit, slope * x_fit + intercept, 'r-', lw=1.5,
                label=f'Regresion (r={r_val:.3f})')

        # Pearson
        pearson_r, _ = scipy_stats.pearsonr(pc, tc)
        r2 = 1 - ((pc - tc)**2).sum() / ((tc - tc.mean())**2).sum() if tc.std() > 0 else 0
        rmse = np.sqrt(((pc - tc)**2).mean())
        mae = np.abs(pc - tc).mean()

        ax.set_xlabel('Proporcion Real', fontsize=11)
        ax.set_ylabel('Proporcion Predicha', fontsize=11)
        ax.set_title(f'{name}', fontsize=13, fontweight='bold', color=color)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal')
        ax.legend(loc='upper left', fontsize=9)

        # Texto con metricas
        txt = f'R²={r2:.4f}\nPearson={pearson_r:.4f}\nRMSE={rmse:.4f}\nMAE={mae:.4f}'
        ax.text(0.97, 0.03, txt, transform=ax.transAxes, fontsize=9,
                va='bottom', ha='right', bbox=dict(boxstyle='round', fc='white', alpha=0.8))

    fig.suptitle('Test New Orleans - Prediccion vs Real por Clase', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '01_scatter_por_clase.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [1] Scatter por clase guardado")


def plot_residuos(y_pred, y_true, class_names, colors, output_dir):
    """Grafico de residuos (error) por clase."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        tc = y_true[:, i]
        residuo = y_pred[:, i] - tc

        ax.scatter(tc, residuo, alpha=0.08, s=8, color=color, rasterized=True)
        ax.axhline(0, color='k', ls='--', lw=1.5)

        # Tendencia del sesgo
        bins = np.linspace(0, max(tc.max(), 0.01), 20)
        bin_centers, bin_means, bin_stds = [], [], []
        for b in range(len(bins) - 1):
            mask = (tc >= bins[b]) & (tc < bins[b+1])
            if mask.sum() > 10:
                bin_centers.append((bins[b] + bins[b+1]) / 2)
                bin_means.append(residuo[mask].mean())
                bin_stds.append(residuo[mask].std())
        if bin_centers:
            ax.plot(bin_centers, bin_means, 'r-', lw=2, label='Sesgo medio')
            ax.fill_between(bin_centers,
                           np.array(bin_means) - np.array(bin_stds),
                           np.array(bin_means) + np.array(bin_stds),
                           alpha=0.2, color='red', label='±1 std')

        bias = residuo.mean()
        ax.set_xlabel('Proporcion Real', fontsize=11)
        ax.set_ylabel('Residuo (Pred - Real)', fontsize=11)
        ax.set_title(f'{name} (bias={bias:+.4f})', fontsize=13, fontweight='bold', color=color)
        ax.legend(loc='upper right', fontsize=9)

    fig.suptitle('Test New Orleans - Residuos por Clase', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '02_residuos_por_clase.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [2] Residuos por clase guardado")


def plot_histograma_errores(y_pred, y_true, class_names, colors, output_dir):
    """Histograma de errores absolutos por clase."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        error = np.abs(y_pred[:, i] - y_true[:, i])

        ax.hist(error, bins=80, color=color, alpha=0.7, edgecolor='white', lw=0.3)
        ax.axvline(error.mean(), color='red', ls='--', lw=2, label=f'MAE={error.mean():.4f}')
        ax.axvline(np.median(error), color='blue', ls=':', lw=2, label=f'Mediana={np.median(error):.4f}')
        ax.axvline(np.percentile(error, 90), color='orange', ls='-.', lw=1.5,
                   label=f'P90={np.percentile(error, 90):.4f}')

        pct5 = (error < 0.05).mean() * 100
        pct10 = (error < 0.10).mean() * 100

        ax.set_xlabel('Error Absoluto', fontsize=11)
        ax.set_ylabel('Frecuencia', fontsize=11)
        ax.set_title(f'{name}', fontsize=13, fontweight='bold', color=color)
        ax.legend(fontsize=9)
        ax.text(0.97, 0.65, f'<0.05: {pct5:.1f}%\n<0.10: {pct10:.1f}%',
                transform=ax.transAxes, fontsize=10, ha='right',
                bbox=dict(boxstyle='round', fc='white', alpha=0.8))

    fig.suptitle('Test New Orleans - Distribucion de Errores Absolutos', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '03_histograma_errores.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [3] Histograma de errores guardado")


def plot_training_curves(history, output_dir):
    """Curvas de entrenamiento (loss, R2, RMSE)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    ax = axes[0]
    ax.plot(epochs, history['train_loss'], 'b-', lw=2, label='Train')
    ax.plot(epochs, history['val_loss'], 'r-', lw=2, label='Val')
    ax.set_xlabel('Epoca')
    ax.set_ylabel('Loss')
    ax.set_title('Loss (HybridLoss)', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # R2
    ax = axes[1]
    ax.plot(epochs, history['val_r2'], 'g-', lw=2)
    best_ep = np.argmax(history['val_r2']) + 1
    best_r2 = max(history['val_r2'])
    ax.axhline(best_r2, color='green', ls=':', alpha=0.5)
    ax.axvline(best_ep, color='green', ls=':', alpha=0.5)
    ax.scatter([best_ep], [best_r2], color='red', s=100, zorder=5,
               label=f'Best: R²={best_r2:.4f} (ep {best_ep})')
    ax.set_xlabel('Epoca')
    ax.set_ylabel('R²')
    ax.set_title('R² Validacion', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # RMSE
    ax = axes[2]
    ax.plot(epochs, history['val_rmse'], 'm-', lw=2)
    best_rmse_ep = np.argmin(history['val_rmse']) + 1
    best_rmse = min(history['val_rmse'])
    ax.scatter([best_rmse_ep], [best_rmse], color='red', s=100, zorder=5,
               label=f'Best: RMSE={best_rmse:.4f} (ep {best_rmse_ep})')
    ax.set_xlabel('Epoca')
    ax.set_ylabel('RMSE')
    ax.set_title('RMSE Validacion', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle('Curvas de Entrenamiento v3 (50 epocas, 16 regiones)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '04_training_curves.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [4] Curvas de entrenamiento guardadas")


def plot_resumen_barras(metricas, class_names, colors, output_dir):
    """Barras comparativas de R2, RMSE, MAE, Pearson por clase."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    metric_names = ['R2', 'RMSE', 'MAE', 'Pearson_r']
    metric_labels = ['R²', 'RMSE', 'MAE', 'Pearson r']

    for ax, mname, mlabel in zip(axes, metric_names, metric_labels):
        vals = [metricas['por_clase'][cn][mname] for cn in class_names]
        bars = ax.bar(class_names, vals, color=colors, edgecolor='black', lw=0.5)
        ax.set_title(mlabel, fontsize=13, fontweight='bold')
        ax.set_ylim(0, max(max(vals) * 1.2, 0.01))

        # Valor encima de cada barra
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        # Linea global
        if mname in metricas['global']:
            ax.axhline(metricas['global'][mname], color='red', ls='--', lw=1.5,
                       label=f'Global: {metricas["global"][mname]:.4f}')
            ax.legend(fontsize=9)

    fig.suptitle('Test New Orleans - Metricas por Clase', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '05_resumen_barras.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [5] Resumen de barras guardado")


def plot_correlacion_matrix(y_pred, y_true, class_names, output_dir):
    """Matriz de correlacion entre clases predichas y reales."""
    n_classes = len(class_names)
    corr_matrix = np.zeros((n_classes, n_classes))

    for i in range(n_classes):
        for j in range(n_classes):
            r, _ = scipy_stats.pearsonr(y_pred[:, i], y_true[:, j])
            corr_matrix[i, j] = r

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr_matrix, cmap='RdYlGn', vmin=-1, vmax=1, aspect='equal')

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels([f'{n}\n(Real)' for n in class_names], fontsize=11)
    ax.set_yticklabels([f'{n}\n(Pred)' for n in class_names], fontsize=11)

    for i in range(n_classes):
        for j in range(n_classes):
            color = 'white' if abs(corr_matrix[i, j]) > 0.5 else 'black'
            ax.text(j, i, f'{corr_matrix[i, j]:.3f}', ha='center', va='center',
                    fontsize=12, fontweight='bold', color=color)

    plt.colorbar(im, ax=ax, label='Pearson r')
    ax.set_title('Matriz de Correlacion Pred vs Real\n(Test New Orleans)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '06_correlacion_matrix.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [6] Matriz de correlacion guardada")


def plot_distribucion_proporciones(y_pred, y_true, class_names, colors, output_dir):
    """Comparacion de distribuciones de proporciones predichas vs reales."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        bins = np.linspace(0, 1, 50)

        ax.hist(y_true[:, i], bins=bins, alpha=0.5, color='blue', label='Real', density=True)
        ax.hist(y_pred[:, i], bins=bins, alpha=0.5, color='red', label='Predicho', density=True)

        # KS test
        ks_stat, ks_pval = scipy_stats.ks_2samp(y_true[:, i], y_pred[:, i])

        ax.set_xlabel('Proporcion', fontsize=11)
        ax.set_ylabel('Densidad', fontsize=11)
        ax.set_title(f'{name}', fontsize=13, fontweight='bold', color=color)
        ax.legend(fontsize=10)
        ax.text(0.97, 0.85, f'KS stat={ks_stat:.4f}\nKS p={ks_pval:.2e}',
                transform=ax.transAxes, fontsize=9, ha='right',
                bbox=dict(boxstyle='round', fc='white', alpha=0.8))

    fig.suptitle('Test New Orleans - Distribucion de Proporciones', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '07_distribucion_proporciones.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [7] Distribucion de proporciones guardada")


def plot_error_vs_proporcion(y_pred, y_true, class_names, colors, output_dir):
    """Error absoluto medio en funcion de la proporcion real (bins)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        tc = y_true[:, i]
        error = np.abs(y_pred[:, i] - tc)

        # Binning
        bins = np.linspace(0, max(tc.max(), 0.01), 25)
        bin_centers, bin_mae, bin_count = [], [], []
        for b in range(len(bins) - 1):
            mask = (tc >= bins[b]) & (tc < bins[b+1])
            if mask.sum() > 5:
                bin_centers.append((bins[b] + bins[b+1]) / 2)
                bin_mae.append(error[mask].mean())
                bin_count.append(mask.sum())

        if bin_centers:
            sizes = np.array(bin_count) / max(bin_count) * 200 + 20
            ax.scatter(bin_centers, bin_mae, s=sizes, color=color, alpha=0.7,
                       edgecolor='black', lw=0.5)
            ax.plot(bin_centers, bin_mae, color=color, lw=1.5, alpha=0.5)

        ax.set_xlabel('Proporcion Real', fontsize=11)
        ax.set_ylabel('MAE por Bin', fontsize=11)
        ax.set_title(f'{name}', fontsize=13, fontweight='bold', color=color)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Test New Orleans - Error vs Proporcion Real\n(tamano = n muestras en bin)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '08_error_vs_proporcion.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [8] Error vs proporcion guardado")


def plot_composicion_ternario(y_pred, y_true, class_names, output_dir):
    """Grafico comparando composicion predicha vs real (stacked bars agrupadas)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Media global
    mean_true = y_true.mean(axis=0)
    mean_pred = y_pred.mean(axis=0)

    colors = CONFIG['class_colors']

    for ax, data, title in zip(axes, [mean_true, mean_pred], ['Real', 'Predicho']):
        bottom = 0
        for i, (name, color) in enumerate(zip(class_names, colors)):
            ax.bar(0, data[i], bottom=bottom, color=color, label=name, edgecolor='white', lw=0.5)
            if data[i] > 0.03:
                ax.text(0, bottom + data[i]/2, f'{data[i]*100:.1f}%',
                        ha='center', va='center', fontsize=11, fontweight='bold')
            bottom += data[i]
        ax.set_title(f'{title}', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Proporcion')
        ax.set_xticks([])
        ax.legend(loc='upper right')

    fig.suptitle('Test New Orleans - Composicion Media', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '09_composicion_media.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [9] Composicion media guardada")


def plot_qq_por_clase(y_pred, y_true, class_names, colors, output_dir):
    """Q-Q plot de errores por clase."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.ravel()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        residuo = y_pred[:, i] - y_true[:, i]
        scipy_stats.probplot(residuo, dist='norm', plot=ax)
        ax.set_title(f'{name} - Q-Q Plot de Residuos', fontsize=12, fontweight='bold', color=color)
        ax.get_lines()[0].set_color(color)
        ax.get_lines()[0].set_markersize(2)
        ax.get_lines()[0].set_alpha(0.3)

    fig.suptitle('Test New Orleans - Q-Q Plot de Residuos', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '10_qq_residuos.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("  [10] Q-Q plots guardados")


def generar_reporte_txt(metricas, history, output_dir):
    """Genera reporte en texto plano."""
    lines = []
    lines.append("=" * 70)
    lines.append("  REPORTE DE EVALUACION - MODELO DINOv2+DeepSet v3")
    lines.append("  Test: New Orleans / Delta Mississippi, Louisiana")
    lines.append("  (Region independiente - NO incluida en train ni val)")
    lines.append("=" * 70)

    lines.append(f"\n  Modelo: DINOv2-ViT-B/14 + DeepSet (frozen backbone)")
    lines.append(f"  Entrenamiento: 50 epocas, 16 regiones, 108K parches")
    lines.append(f"  Mejor epoca: {np.argmax(history['val_r2'])+1}")
    lines.append(f"  N muestras test: {metricas['global']['n_samples']}")

    lines.append(f"\n{'='*70}")
    lines.append(f"  METRICAS GLOBALES")
    lines.append(f"{'='*70}")
    g = metricas['global']
    lines.append(f"  R² global:     {g['R2']:.4f}")
    lines.append(f"  RMSE global:   {g['RMSE']:.4f}")
    lines.append(f"  MAE global:    {g['MAE']:.4f}")
    lines.append(f"  Pearson r:     {g['Pearson_r']:.4f}")
    lines.append(f"  Pearson p:     {g['Pearson_pvalue']:.2e}")

    lines.append(f"\n{'='*70}")
    lines.append(f"  METRICAS POR CLASE")
    lines.append(f"{'='*70}")

    header = f"  {'Clase':<14} | {'R²':>7} | {'RMSE':>7} | {'MAE':>7} | {'Pearson':>7} | {'Bias':>8} | {'P90':>7} | {'<5%':>6} | {'<10%':>6}"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))

    for name in CONFIG['class_names']:
        c = metricas['por_clase'][name]
        lines.append(f"  {name:<14} | {c['R2']:>7.4f} | {c['RMSE']:>7.4f} | {c['MAE']:>7.4f} | "
                     f"{c['Pearson_r']:>7.4f} | {c['Bias']:>+8.4f} | {c['Error_P90']:>7.4f} | "
                     f"{c['Pct_error_lt_005']:>5.1f}% | {c['Pct_error_lt_010']:>5.1f}%")

    lines.append(f"\n{'='*70}")
    lines.append(f"  DISTRIBUCION DE PROPORCIONES")
    lines.append(f"{'='*70}")
    lines.append(f"  {'Clase':<14} | {'Mean Pred':>10} | {'Mean Real':>10} | {'Std Pred':>10} | {'Std Real':>10}")
    lines.append("  " + "-" * 60)
    for name in CONFIG['class_names']:
        c = metricas['por_clase'][name]
        lines.append(f"  {name:<14} | {c['Mean_pred']:>10.4f} | {c['Mean_true']:>10.4f} | "
                     f"{c['Std_pred']:>10.4f} | {c['Std_true']:>10.4f}")

    lines.append(f"\n{'='*70}")
    lines.append(f"  COMPARACION CON MODELO ANTERIOR")
    lines.append(f"{'='*70}")
    lines.append(f"  v1 (5 regiones, 21K parches):  R²=0.8417 (val), R²=-0.49 (Chesapeake test)")
    lines.append(f"  v3 (16 regiones, 108K parches): R²={g['R2']:.4f} (New Orleans test)")
    lines.append(f"  Nota: v1 fallo en agua (0.7% detectado vs 22% real en Chesapeake)")
    lines.append(f"        v3 entrenado con regiones costeras/acuaticas diversas")

    lines.append(f"\n{'='*70}")
    lines.append(f"  ARCHIVOS GENERADOS")
    lines.append(f"{'='*70}")
    files = [
        '01_scatter_por_clase.png      - Prediccion vs Real (scatter + regresion)',
        '02_residuos_por_clase.png     - Residuos con tendencia de sesgo',
        '03_histograma_errores.png     - Distribucion de errores absolutos',
        '04_training_curves.png        - Curvas de entrenamiento (Loss, R2, RMSE)',
        '05_resumen_barras.png         - Barras comparativas por clase',
        '06_correlacion_matrix.png     - Matriz de correlacion Pred vs Real',
        '07_distribucion_proporciones.png - Histograma Real vs Predicho',
        '08_error_vs_proporcion.png    - MAE en funcion de proporcion real',
        '09_composicion_media.png      - Composicion media stacked',
        '10_qq_residuos.png            - Q-Q plots de normalidad de residuos',
        'metricas_test_v3.json         - Metricas completas en JSON',
        'predicciones_test_v3.npz      - Predicciones y targets numpy',
        'reporte_test_v3.txt           - Este reporte',
    ]
    for f in files:
        lines.append(f"  {f}")

    lines.append(f"\n{'='*70}")

    report = '\n'.join(lines)

    with open(output_dir / 'reporte_test_v3.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print("  [*] Reporte TXT guardado")
    return report


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 70)
    print("  EVALUACION COMPLETA - TEST NEW ORLEANS")
    print("  Modelo: DINOv2+DeepSet v3 (16 regiones)")
    print("=" * 70)

    output_dir = Path(CONFIG['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device}")

    # -------------------------------------------------
    # 1. Cargar modelo
    # -------------------------------------------------
    print("\n[1/5] CARGANDO MODELO")
    ck = torch.load(CONFIG['checkpoint_path'], map_location='cpu', weights_only=False)
    print(f"  Checkpoint: epoca {ck['epoch']}, R2_val={ck['best_val_r2']:.4f}")

    model = DINOv2DeepSet(
        dinov2_model=CONFIG['dinov2_model'],
        freeze_backbone=CONFIG['freeze_backbone'],
        input_channels=CONFIG['input_channels'],
        feature_dim=CONFIG['feature_dim'],
        hidden_dims=CONFIG['hidden_dims'],
        num_classes=CONFIG['num_classes'],
        aggregation=CONFIG['aggregation'],
        dropout=CONFIG['dropout']
    )
    model.load_state_dict(ck['model_state_dict'])
    model.to(device).eval()

    # -------------------------------------------------
    # 2. Cargar datos TEST
    # -------------------------------------------------
    print("\n[2/5] CARGANDO DATOS TEST (New Orleans)")
    data_dir = Path(CONFIG['data_dir'])
    test_ds = PatchDataset(data_dir / 'test_patches.npy', data_dir / 'test_proportions.npy')
    test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'], num_workers=0, pin_memory=True)
    print(f"  Test: {len(test_ds)} muestras, {len(test_loader)} batches")

    # -------------------------------------------------
    # 3. Predicciones
    # -------------------------------------------------
    print("\n[3/5] GENERANDO PREDICCIONES")
    y_pred, y_true = predecir(model, test_loader, device)
    print(f"  Predicciones: {y_pred.shape}")

    # Guardar predicciones
    np.savez(output_dir / 'predicciones_test_v3.npz', y_pred=y_pred, y_true=y_true)

    # -------------------------------------------------
    # 4. Calcular metricas
    # -------------------------------------------------
    print("\n[4/5] CALCULANDO METRICAS")
    metricas = calcular_metricas(y_pred, y_true, CONFIG['class_names'])

    # Guardar JSON
    with open(output_dir / 'metricas_test_v3.json', 'w') as f:
        json.dump(metricas, f, indent=2)

    # Print resumen
    g = metricas['global']
    print(f"\n  === RESULTADOS TEST NEW ORLEANS ===")
    print(f"  R² global:   {g['R2']:.4f}")
    print(f"  RMSE:        {g['RMSE']:.4f}")
    print(f"  MAE:         {g['MAE']:.4f}")
    print(f"  Pearson r:   {g['Pearson_r']:.4f}")

    print(f"\n  Por clase:")
    for name in CONFIG['class_names']:
        c = metricas['por_clase'][name]
        print(f"    {name:<14}: R²={c['R2']:.4f}  RMSE={c['RMSE']:.4f}  "
              f"MAE={c['MAE']:.4f}  Pearson={c['Pearson_r']:.4f}  Bias={c['Bias']:+.4f}")

    # -------------------------------------------------
    # 5. Generar graficas
    # -------------------------------------------------
    print("\n[5/5] GENERANDO GRAFICAS")
    names = CONFIG['class_names']
    colors = CONFIG['class_colors']

    plot_scatter_por_clase(y_pred, y_true, names, colors, output_dir)
    plot_residuos(y_pred, y_true, names, colors, output_dir)
    plot_histograma_errores(y_pred, y_true, names, colors, output_dir)
    plot_training_curves(ck['history'], output_dir)
    plot_resumen_barras(metricas, names, colors, output_dir)
    plot_correlacion_matrix(y_pred, y_true, names, output_dir)
    plot_distribucion_proporciones(y_pred, y_true, names, colors, output_dir)
    plot_error_vs_proporcion(y_pred, y_true, names, colors, output_dir)
    plot_composicion_ternario(y_pred, y_true, names, output_dir)
    plot_qq_por_clase(y_pred, y_true, names, colors, output_dir)

    # Reporte
    report = generar_reporte_txt(metricas, ck['history'], output_dir)
    print(f"\n{report}")

    print(f"\n  Todos los resultados en: {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
