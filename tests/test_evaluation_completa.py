"""
Test de Evaluación Completa - Sistema HACK
==========================================

Entrena el modelo con datos sintéticos y genera:
- Gráficas de dispersión por clase (predicted vs actual)
- Correlación de Pearson por clase
- Línea de tendencia (regresión lineal)
- MAE y RMSE por clase

Uso:
    python tests/test_evaluation_completa.py
"""

import sys
import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.deepset import DeepSetModel, ProportionLoss
from utils.dataset import SyntheticSpectralDataset, BagCollator
from utils.metrics import compute_r2, compute_rmse, compute_mae

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("matplotlib no disponible. Se generarán solo métricas numéricas.")


# ============================================================================
# Configuración
# ============================================================================

CONFIG = {
    'n_train': 800,
    'n_val': 200,
    'n_classes': 4,
    'class_names': ['Vegetacion', 'Suelo', 'Agua', 'Urbano'],
    'class_colors': ['#2E7D32', '#8B4513', '#1565C0', '#616161'],
    'min_instances': 8,
    'max_instances': 16,
    'patch_size': 32,
    'channels': 4,
    'batch_size': 16,
    'epochs': 15,
    'lr': 0.001,
    'feature_dim': 256,
    'hidden_dims': [128, 64],
    'output_dir': 'results_evaluation',
}


# ============================================================================
# Entrenamiento
# ============================================================================

def entrenar_modelo(model, train_loader, val_loader, config, device):
    """Entrena el modelo y retorna historial."""
    criterion = ProportionLoss(loss_type='hybrid', alpha=0.3)
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    history = {'train_loss': [], 'val_loss': [], 'val_r2': []}
    best_r2 = -float('inf')

    for epoch in range(1, config['epochs'] + 1):
        # Train
        model.train()
        epoch_loss = 0
        n_batches = 0
        for patches, targets, masks in train_loader:
            patches, targets, masks = patches.to(device), targets.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(patches, masks)
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / n_batches

        # Validation
        model.eval()
        all_preds, all_targets = [], []
        val_loss_total = 0
        n_val = 0
        with torch.no_grad():
            for patches, targets, masks in val_loader:
                patches, targets, masks = patches.to(device), targets.to(device), masks.to(device)
                preds = model(patches, masks)
                val_loss_total += criterion(preds, targets).item()
                n_val += 1
                all_preds.append(preds.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        val_loss = val_loss_total / n_val
        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)
        val_r2 = compute_r2(all_preds, all_targets)

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_r2'].append(val_r2)

        if val_r2 > best_r2:
            best_r2 = val_r2

        print(f"  Epoch {epoch:02d}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val R²: {val_r2:.4f}")

    return history, all_preds, all_targets


# ============================================================================
# Métricas Detalladas
# ============================================================================

def calcular_metricas_completas(y_pred, y_true, class_names):
    """Calcula todas las métricas por clase y globales."""
    n_classes = len(class_names)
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

        # Pearson
        pearson_r, pearson_p = stats.pearsonr(true_c, pred_c)

        # Línea de tendencia (regresión lineal)
        slope, intercept, r_value, p_value, std_err = stats.linregress(true_c, pred_c)

        resultados[name] = {
            'r2': compute_r2(pred_c, true_c),
            'rmse': compute_rmse(pred_c, true_c),
            'mae': compute_mae(pred_c, true_c),
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'slope': slope,
            'intercept': intercept,
            'std_err': std_err,
        }

    return resultados


def imprimir_metricas(resultados, class_names):
    """Imprime métricas de forma legible."""
    print("\n" + "=" * 70)
    print("RESULTADOS DE EVALUACION")
    print("=" * 70)

    g = resultados['global']
    print(f"\n  METRICAS GLOBALES")
    print(f"  {'-' * 40}")
    print(f"  R2 Score:     {g['r2']:.4f}")
    print(f"  RMSE:         {g['rmse']:.4f}")
    print(f"  MAE:          {g['mae']:.4f}")

    print(f"\n  METRICAS POR CLASE")
    print(f"  {'-' * 66}")
    print(f"  {'Clase':<14} {'R2':>8} {'RMSE':>8} {'MAE':>8} {'Pearson r':>10} {'p-value':>10}")
    print(f"  {'-' * 66}")

    for name in class_names:
        m = resultados[name]
        print(f"  {name:<14} {m['r2']:>8.4f} {m['rmse']:>8.4f} {m['mae']:>8.4f} "
              f"{m['pearson_r']:>10.4f} {m['pearson_p']:>10.2e}")

    print(f"  {'-' * 66}")

    print(f"\n  LINEAS DE TENDENCIA (y = slope * x + intercept)")
    print(f"  {'-' * 50}")
    for name in class_names:
        m = resultados[name]
        print(f"  {name:<14} y = {m['slope']:.4f}x + {m['intercept']:.4f}  "
              f"(std_err: {m['std_err']:.4f})")

    print("=" * 70)


# ============================================================================
# Gráficas
# ============================================================================

def generar_graficas_dispersion(y_pred, y_true, resultados, config, output_dir):
    """Genera gráficas de dispersión por clase con línea de tendencia."""
    if not HAS_MATPLOTLIB:
        print("No se pueden generar gráficas (matplotlib no disponible)")
        return

    class_names = config['class_names']
    colors = config['class_colors']
    n_classes = len(class_names)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        m = resultados[name]
        pred_c = y_pred[:, i]
        true_c = y_true[:, i]

        # Scatter plot
        ax.scatter(true_c, pred_c, alpha=0.4, s=20, color=color, edgecolors='none')

        # Línea perfecta (y = x)
        lim = [0, max(true_c.max(), pred_c.max()) * 1.05]
        ax.plot(lim, lim, 'k--', alpha=0.3, linewidth=1, label='Ideal (y=x)')

        # Línea de tendencia
        x_trend = np.linspace(true_c.min(), true_c.max(), 100)
        y_trend = m['slope'] * x_trend + m['intercept']
        ax.plot(x_trend, y_trend, color='red', linewidth=2, alpha=0.8,
                label=f'Tendencia (y={m["slope"]:.3f}x+{m["intercept"]:.3f})')

        # Etiquetas y métricas
        ax.set_xlabel('Proporción Real', fontsize=11)
        ax.set_ylabel('Proporción Predicha', fontsize=11)
        ax.set_title(f'{name}', fontsize=14, fontweight='bold', color=color)

        # Texto con métricas
        textstr = (f'R² = {m["r2"]:.4f}\n'
                   f'Pearson r = {m["pearson_r"]:.4f}\n'
                   f'RMSE = {m["rmse"]:.4f}\n'
                   f'MAE = {m["mae"]:.4f}')
        props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='gray')
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=props)

        ax.legend(loc='lower right', fontsize=8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)

    plt.suptitle('Dispersión: Proporción Real vs Predicha por Clase',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = os.path.join(output_dir, 'dispersion_por_clase.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Gráfica guardada: {path}")


def generar_grafica_residuos(y_pred, y_true, config, output_dir):
    """Genera gráficas de residuos por clase."""
    if not HAS_MATPLOTLIB:
        return

    class_names = config['class_names']
    colors = config['class_colors']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[i]
        residuos = y_pred[:, i] - y_true[:, i]

        ax.scatter(y_true[:, i], residuos, alpha=0.4, s=15, color=color, edgecolors='none')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)

        # Bandas de ±1 RMSE
        rmse = compute_rmse(y_pred[:, i], y_true[:, i])
        ax.axhline(y=rmse, color='red', linestyle='--', linewidth=0.8, alpha=0.5, label=f'+RMSE ({rmse:.3f})')
        ax.axhline(y=-rmse, color='red', linestyle='--', linewidth=0.8, alpha=0.5, label=f'-RMSE')

        ax.set_xlabel('Proporción Real', fontsize=11)
        ax.set_ylabel('Residuo (Pred - Real)', fontsize=11)
        ax.set_title(f'{name}', fontsize=13, fontweight='bold', color=color)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    plt.suptitle('Residuos por Clase', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = os.path.join(output_dir, 'residuos_por_clase.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Gráfica guardada: {path}")


def generar_grafica_entrenamiento(history, output_dir):
    """Genera gráfica de curvas de entrenamiento."""
    if not HAS_MATPLOTLIB:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Train Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Val Loss')
    ax1.set_xlabel('Época', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Curvas de Pérdida', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # R²
    ax2.plot(epochs, history['val_r2'], 'g-', linewidth=2, label='Val R²')
    ax2.set_xlabel('Época', fontsize=12)
    ax2.set_ylabel('R²', fontsize=12)
    ax2.set_title('R² en Validación', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    best_epoch = np.argmax(history['val_r2']) + 1
    best_r2 = max(history['val_r2'])
    ax2.axvline(x=best_epoch, color='orange', linestyle='--', alpha=0.7)
    ax2.annotate(f'Mejor: R²={best_r2:.4f} (ep.{best_epoch})',
                 xy=(best_epoch, best_r2), fontsize=10,
                 xytext=(best_epoch + 1, best_r2 - 0.05),
                 arrowprops=dict(arrowstyle='->', color='orange'))

    plt.tight_layout()

    path = os.path.join(output_dir, 'curvas_entrenamiento.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Gráfica guardada: {path}")


def generar_grafica_resumen(resultados, config, output_dir):
    """Genera gráfica resumen con barras de métricas por clase."""
    if not HAS_MATPLOTLIB:
        return

    class_names = config['class_names']
    colors = config['class_colors']

    metricas = ['r2', 'pearson_r', 'rmse', 'mae']
    titulos = ['R² Score', 'Pearson r', 'RMSE', 'MAE']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (metrica, titulo) in enumerate(zip(metricas, titulos)):
        ax = axes[idx]
        valores = [resultados[name][metrica] for name in class_names]

        bars = ax.bar(class_names, valores, color=colors, alpha=0.8, edgecolor='white', linewidth=1.5)

        # Valor sobre cada barra
        for bar, val in zip(bars, valores):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.set_ylabel(titulo, fontsize=11)
        ax.grid(True, axis='y', alpha=0.3)

        if metrica in ['r2', 'pearson_r']:
            ax.set_ylim(0, 1.15)
        else:
            ax.set_ylim(0, max(valores) * 1.3)

    plt.suptitle('Resumen de Métricas por Clase', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = os.path.join(output_dir, 'resumen_metricas.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Gráfica guardada: {path}")


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 70)
    print("  TEST DE EVALUACION COMPLETA - SISTEMA HACK")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Dispositivo: {device}")

    # Crear directorio de resultados
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        CONFIG['output_dir']
    )
    os.makedirs(output_dir, exist_ok=True)
    print(f"  Resultados en: {output_dir}")

    # -------------------------------------------------
    # 1. Crear datasets
    # -------------------------------------------------
    print(f"\n  Generando datos sintéticos...")

    train_dataset = SyntheticSpectralDataset(
        num_samples=CONFIG['n_train'],
        num_classes=CONFIG['n_classes'],
        min_instances=CONFIG['min_instances'],
        max_instances=CONFIG['max_instances'],
        patch_size=CONFIG['patch_size'],
        channels=CONFIG['channels'],
        seed=42
    )

    val_dataset = SyntheticSpectralDataset(
        num_samples=CONFIG['n_val'],
        num_classes=CONFIG['n_classes'],
        min_instances=CONFIG['min_instances'],
        max_instances=CONFIG['max_instances'],
        patch_size=CONFIG['patch_size'],
        channels=CONFIG['channels'],
        seed=123
    )

    collator = BagCollator(max_instances=CONFIG['max_instances'])
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'],
                              shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'],
                            shuffle=False, collate_fn=collator)

    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val:   {len(val_dataset)} samples")

    # -------------------------------------------------
    # 2. Crear modelo
    # -------------------------------------------------
    print(f"\n  Creando modelo DeepSet...")
    model = DeepSetModel(
        backbone='resnet18',
        pretrained=True,
        input_channels=CONFIG['channels'],
        feature_dim=CONFIG['feature_dim'],
        hidden_dims=CONFIG['hidden_dims'],
        num_classes=CONFIG['n_classes'],
        aggregation='mean',
        dropout=0.3
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parámetros entrenables: {n_params:,}")

    # -------------------------------------------------
    # 3. Entrenar
    # -------------------------------------------------
    print(f"\n  Entrenando ({CONFIG['epochs']} épocas)...")
    print(f"  {'-' * 60}")

    history, y_pred, y_true = entrenar_modelo(
        model, train_loader, val_loader, CONFIG, device
    )

    # -------------------------------------------------
    # 4. Calcular métricas
    # -------------------------------------------------
    resultados = calcular_metricas_completas(
        y_pred, y_true, CONFIG['class_names']
    )
    imprimir_metricas(resultados, CONFIG['class_names'])

    # -------------------------------------------------
    # 5. Generar gráficas
    # -------------------------------------------------
    print("\n  Generando gráficas...")
    generar_graficas_dispersion(y_pred, y_true, resultados, CONFIG, output_dir)
    generar_grafica_residuos(y_pred, y_true, CONFIG, output_dir)
    generar_grafica_entrenamiento(history, output_dir)
    generar_grafica_resumen(resultados, CONFIG, output_dir)

    # -------------------------------------------------
    # 6. Guardar métricas en archivo
    # -------------------------------------------------
    metricas_path = os.path.join(output_dir, 'metricas.txt')
    with open(metricas_path, 'w', encoding='utf-8') as f:
        f.write("HACK Spectral Unmixing - Evaluacion Completa\n")
        f.write("=" * 60 + "\n\n")

        g = resultados['global']
        f.write("METRICAS GLOBALES\n")
        f.write(f"  R²:   {g['r2']:.4f}\n")
        f.write(f"  RMSE: {g['rmse']:.4f}\n")
        f.write(f"  MAE:  {g['mae']:.4f}\n\n")

        f.write("METRICAS POR CLASE\n")
        f.write(f"{'Clase':<14} {'R²':>8} {'RMSE':>8} {'MAE':>8} {'Pearson r':>10} {'p-value':>12}\n")
        f.write("-" * 62 + "\n")
        for name in CONFIG['class_names']:
            m = resultados[name]
            f.write(f"{name:<14} {m['r2']:>8.4f} {m['rmse']:>8.4f} {m['mae']:>8.4f} "
                    f"{m['pearson_r']:>10.4f} {m['pearson_p']:>12.2e}\n")

        f.write("\nLINEAS DE TENDENCIA\n")
        for name in CONFIG['class_names']:
            m = resultados[name]
            f.write(f"  {name}: y = {m['slope']:.4f}x + {m['intercept']:.4f}\n")

    print(f"  Métricas guardadas: {metricas_path}")

    # -------------------------------------------------
    # 7. Guardar predicciones
    # -------------------------------------------------
    np.savez(
        os.path.join(output_dir, 'predicciones.npz'),
        y_pred=y_pred,
        y_true=y_true
    )
    print(f"  Predicciones guardadas: {os.path.join(output_dir, 'predicciones.npz')}")

    print("\n" + "=" * 70)
    print("  EVALUACION COMPLETA FINALIZADA")
    print("=" * 70)
    print(f"\n  Archivos generados en: {output_dir}/")
    print(f"    - dispersion_por_clase.png")
    print(f"    - residuos_por_clase.png")
    print(f"    - curvas_entrenamiento.png")
    print(f"    - resumen_metricas.png")
    print(f"    - metricas.txt")
    print(f"    - predicciones.npz")


if __name__ == '__main__':
    main()
