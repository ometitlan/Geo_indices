"""
Visualización de Resultados - Sistema HACK
==========================================

Genera visualizaciones para análisis y publicación.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from pathlib import Path
from typing import Optional, List, Tuple
import json

# Configuración de estilo
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['figure.titlesize'] = 16


# Paleta de colores consistente
CLASS_COLORS = {
    'Vegetacion': '#228B22',  # Forest Green
    'Suelo': '#D2691E',       # Chocolate
    'Agua': '#1E90FF',        # Dodger Blue
    'Urbano': '#DC143C'       # Crimson
}


def plot_training_history(
    history_path: str,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
):
    """
    Grafica historial de entrenamiento.
    
    Args:
        history_path: Ruta al archivo JSON de historial
        output_path: Ruta para guardar figura (opcional)
    """
    with open(history_path) as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Loss
    ax = axes[0]
    ax.plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    ax.plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training & Validation Loss')
    ax.legend()
    ax.set_ylim(bottom=0)
    
    # R²
    ax = axes[1]
    ax.plot(epochs, history['val_r2'], 'g-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('R²')
    ax.set_title('Validation R²')
    ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5, label='Target (0.9)')
    ax.legend()
    ax.set_ylim(0, 1)
    
    # Learning Rate
    ax = axes[2]
    ax.plot(epochs, history['learning_rate'], 'purple', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.set_yscale('log')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    plt.show()


def plot_proportion_comparison(
    predictions: np.ndarray,
    targets: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 10)
):
    """
    Genera gráficos de comparación predicción vs real por clase.
    """
    n_classes = len(class_names)
    colors = [CLASS_COLORS.get(name, f'C{i}') for i, name in enumerate(class_names)]
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    for c, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[c]
        
        # Scatter plot
        ax.scatter(
            targets[:, c], 
            predictions[:, c], 
            alpha=0.4, 
            s=20, 
            c=color,
            edgecolors='none'
        )
        
        # Línea ideal
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Ideal')
        
        # Línea de regresión
        z = np.polyfit(targets[:, c], predictions[:, c], 1)
        p = np.poly1d(z)
        x_line = np.linspace(0, targets[:, c].max(), 100)
        ax.plot(x_line, p(x_line), color='gray', linestyle='-', 
                linewidth=1.5, alpha=0.7, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')
        
        # R² para esta clase
        ss_res = np.sum((targets[:, c] - predictions[:, c]) ** 2)
        ss_tot = np.sum((targets[:, c] - targets[:, c].mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        
        ax.set_xlabel(f'True {name} Proportion')
        ax.set_ylabel(f'Predicted {name} Proportion')
        ax.set_title(f'{name} (R² = {r2:.3f})')
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc='upper left', fontsize=9)
        ax.set_aspect('equal')
    
    plt.suptitle('Proportion Predictions vs Ground Truth', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    plt.show()


def plot_error_distribution(
    predictions: np.ndarray,
    targets: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8)
):
    """
    Grafica distribución de errores por clase.
    """
    errors = predictions - targets
    n_classes = len(class_names)
    colors = [CLASS_COLORS.get(name, f'C{i}') for i, name in enumerate(class_names)]
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    for c, (name, color) in enumerate(zip(class_names, colors)):
        ax = axes[c]
        
        # Histograma
        ax.hist(errors[:, c], bins=50, color=color, alpha=0.7, edgecolor='black')
        
        # Línea vertical en 0
        ax.axvline(0, color='red', linestyle='--', linewidth=2)
        
        # Estadísticas
        mean_err = errors[:, c].mean()
        std_err = errors[:, c].std()
        
        ax.axvline(mean_err, color='blue', linestyle='-', linewidth=1.5, 
                   label=f'Mean: {mean_err:.3f}')
        
        ax.set_xlabel('Error (Pred - True)')
        ax.set_ylabel('Count')
        ax.set_title(f'{name}\nσ = {std_err:.3f}')
        ax.legend(loc='upper right', fontsize=9)
    
    plt.suptitle('Error Distribution by Class', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    plt.show()


def plot_confusion_heatmap(
    confusion_matrix: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
):
    """
    Grafica matriz de confusión como heatmap.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Normalizar por fila
    cm_normalized = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1, keepdims=True)
    
    im = ax.imshow(cm_normalized, cmap='Blues')
    
    # Añadir colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Proportion', rotation=-90, va="bottom")
    
    # Configurar ejes
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    
    # Rotar labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Añadir texto en cada celda
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = ax.text(
                j, i, f'{confusion_matrix[i, j]}\n({cm_normalized[i, j]:.2%})',
                ha="center", va="center", 
                color="white" if cm_normalized[i, j] > 0.5 else "black",
                fontsize=9
            )
    
    ax.set_title('Confusion Matrix (Per-Instance Classification)')
    ax.set_xlabel('Predicted Class')
    ax.set_ylabel('True Class')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    plt.show()


def plot_bag_examples(
    bags: List[np.ndarray],
    predictions: List[np.ndarray],
    targets: List[np.ndarray],
    class_names: List[str],
    n_examples: int = 4,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12)
):
    """
    Visualiza ejemplos de bags con sus predicciones.
    """
    fig, axes = plt.subplots(n_examples, 5, figsize=figsize)
    colors = [CLASS_COLORS.get(name, f'C{i}') for i, name in enumerate(class_names)]
    
    for i in range(n_examples):
        bag = bags[i]
        pred = predictions[i]
        target = targets[i]
        
        # Mostrar algunos patches del bag
        n_patches = min(4, len(bag))
        for j in range(4):
            ax = axes[i, j]
            if j < n_patches:
                # Convertir de (C, H, W) a (H, W, C) para visualización
                patch = bag[j]
                if patch.shape[0] in [3, 4]:
                    patch = np.transpose(patch, (1, 2, 0))
                
                # Solo RGB
                if patch.shape[-1] >= 3:
                    patch = patch[:, :, :3]
                
                # Normalizar para visualización
                patch = (patch - patch.min()) / (patch.max() - patch.min() + 1e-8)
                
                ax.imshow(patch)
                ax.set_title(f'Patch {j+1}', fontsize=9)
            ax.axis('off')
        
        # Gráfico de barras comparando predicción vs target
        ax = axes[i, 4]
        x = np.arange(len(class_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, target, width, label='True', color='steelblue')
        bars2 = ax.bar(x + width/2, pred, width, label='Predicted', color='coral')
        
        ax.set_ylabel('Proportion')
        ax.set_xticks(x)
        ax.set_xticklabels([n[:4] for n in class_names], rotation=45, fontsize=8)
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title('Proportions', fontsize=9)
    
    plt.suptitle('Bag Examples: Patches and Proportion Predictions', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    plt.show()


def plot_spatial_prediction_map(
    predictions: np.ndarray,
    coordinates: np.ndarray,
    class_idx: int,
    class_name: str,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
):
    """
    Genera mapa espacial de predicciones.
    
    Args:
        predictions: (n_samples, n_classes) predicciones
        coordinates: (n_samples, 2) coordenadas (x, y)
        class_idx: Índice de la clase a visualizar
        class_name: Nombre de la clase
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    scatter = ax.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        c=predictions[:, class_idx],
        cmap='YlGn',
        s=10,
        alpha=0.8
    )
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(f'{class_name} Proportion')
    
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_title(f'Spatial Distribution of {class_name} Predictions')
    ax.set_aspect('equal')
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    plt.show()


def create_summary_figure(
    history_path: str,
    predictions: np.ndarray,
    targets: np.ndarray,
    class_names: List[str],
    output_path: str,
    figsize: Tuple[int, int] = (16, 12)
):
    """
    Crea figura resumen con múltiples gráficos para publicación.
    """
    with open(history_path) as f:
        history = json.load(f)
    
    fig = plt.figure(figsize=figsize)
    
    # Grid de 3x4
    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.3)
    
    epochs = range(1, len(history['train_loss']) + 1)
    colors = [CLASS_COLORS.get(name, f'C{i}') for i, name in enumerate(class_names)]
    
    # --- Fila 1: Training curves ---
    # Loss
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('(A) Training Loss')
    ax1.legend()
    
    # R²
    ax2 = fig.add_subplot(gs[0, 2:4])
    ax2.plot(epochs, history['val_r2'], 'g-', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('R²')
    ax2.set_title('(B) Validation R²')
    ax2.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5)
    ax2.set_ylim(0, 1)
    
    # --- Fila 2-3: Scatter plots por clase ---
    for c, (name, color) in enumerate(zip(class_names, colors)):
        row = 1 + c // 2
        col = (c % 2) * 2
        ax = fig.add_subplot(gs[row, col:col+2])
        
        ax.scatter(targets[:, c], predictions[:, c], alpha=0.4, s=15, c=color)
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2)
        
        # R²
        ss_res = np.sum((targets[:, c] - predictions[:, c]) ** 2)
        ss_tot = np.sum((targets[:, c] - targets[:, c].mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        
        ax.set_xlabel(f'True Proportion')
        ax.set_ylabel(f'Predicted Proportion')
        ax.set_title(f'({chr(67+c)}) {name} (R² = {r2:.3f})')
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal')
    
    plt.suptitle('Sistema HACK - Spectral Unmixing Results', fontsize=16, y=0.98)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved summary figure: {output_path}")
    
    plt.show()


# ============================================================================
# Main - Ejemplo de uso
# ============================================================================

if __name__ == "__main__":
    # Generar datos de ejemplo
    np.random.seed(42)
    n_samples = 200
    n_classes = 4
    class_names = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']
    
    # Targets aleatorios (proporciones)
    targets = np.random.dirichlet(np.ones(n_classes), n_samples)
    
    # Predicciones = targets + ruido
    predictions = targets + np.random.randn(n_samples, n_classes) * 0.08
    predictions = np.clip(predictions, 0, 1)
    predictions = predictions / predictions.sum(axis=1, keepdims=True)
    
    # Historial de entrenamiento ficticio
    epochs = 50
    history = {
        'train_loss': [0.5 * np.exp(-i/15) + 0.05 + np.random.randn()*0.01 for i in range(epochs)],
        'val_loss': [0.55 * np.exp(-i/15) + 0.06 + np.random.randn()*0.015 for i in range(epochs)],
        'val_r2': [1 - 0.5*np.exp(-i/10) + np.random.randn()*0.02 for i in range(epochs)],
        'learning_rate': [0.001 * (0.5 + 0.5*np.cos(np.pi*i/epochs)) for i in range(epochs)]
    }
    
    # Guardar historial temporal
    import tempfile
    import os
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(history, f)
        history_path = f.name
    
    print("Generando visualizaciones de ejemplo...\n")
    
    # Generar gráficos
    plot_training_history(history_path)
    plot_proportion_comparison(predictions, targets, class_names)
    plot_error_distribution(predictions, targets, class_names)
    
    # Limpiar archivo temporal
    os.unlink(history_path)
    
    print("\n¡Visualizaciones completadas!")
