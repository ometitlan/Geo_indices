"""
Ejemplo 3: Visualización de Resultados
======================================

Este script muestra cómo visualizar los resultados
del modelo HACK con matplotlib.

Uso:
    python examples/03_visualizacion.py
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Intentar importar matplotlib
try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Advertencia: matplotlib no instalado. Instalarlo con: pip install matplotlib")


def crear_mapa_sintetico(size=50):
    """
    Crea un mapa de proporciones sintético para demostración.

    Simula una región con:
    - Vegetación en el centro
    - Agua en la esquina inferior izquierda
    - Urbano en la esquina superior derecha
    - Suelo disperso
    """
    proportions = np.zeros((size, size, 4), dtype=np.float32)

    for i in range(size):
        for j in range(size):
            # Coordenadas normalizadas
            y, x = i / size, j / size

            # Vegetación: máximo en el centro
            dist_center = np.sqrt((y - 0.5)**2 + (x - 0.5)**2)
            veg = max(0, 1 - dist_center * 2) * 0.8

            # Agua: esquina inferior izquierda
            dist_water = np.sqrt((y - 0.9)**2 + (x - 0.1)**2)
            water = max(0, 1 - dist_water * 3) * 0.9

            # Urbano: esquina superior derecha
            dist_urban = np.sqrt((y - 0.1)**2 + (x - 0.9)**2)
            urban = max(0, 1 - dist_urban * 3) * 0.85

            # Suelo: lo que queda
            soil = max(0, 1 - veg - water - urban) * 0.5

            # Normalizar para que sumen 1
            total = veg + soil + water + urban
            if total > 0:
                proportions[i, j] = [veg/total, soil/total, water/total, urban/total]
            else:
                proportions[i, j] = [0.25, 0.25, 0.25, 0.25]

    return proportions


def visualizar_proporciones(proportions_map, save_path=None):
    """
    Visualiza un mapa de proporciones con subplots para cada clase.

    Args:
        proportions_map: numpy array de shape (H, W, 4)
        save_path: ruta para guardar la figura (opcional)
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib no disponible")
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
    cmaps = ['Greens', 'YlOrBr', 'Blues', 'Greys']

    # Plot de cada clase
    for i, (name, cmap) in enumerate(zip(class_names, cmaps)):
        im = axes[i].imshow(proportions_map[:, :, i], cmap=cmap, vmin=0, vmax=1)
        axes[i].set_title(f'{name}', fontsize=14, fontweight='bold')
        axes[i].axis('off')
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)

    # Composición RGB
    rgb = np.stack([
        proportions_map[:, :, 3],  # Urbano -> Rojo
        proportions_map[:, :, 0],  # Vegetación -> Verde
        proportions_map[:, :, 2],  # Agua -> Azul
    ], axis=-1)

    axes[4].imshow(rgb)
    axes[4].set_title('Composición RGB\n(R=Urbano, G=Veg, B=Agua)',
                      fontsize=14, fontweight='bold')
    axes[4].axis('off')

    # Clase dominante
    dominant = np.argmax(proportions_map, axis=-1)
    colors = ['#2E7D32', '#8B4513', '#1565C0', '#424242']
    cmap_dominant = mcolors.ListedColormap(colors)

    im = axes[5].imshow(dominant, cmap=cmap_dominant, vmin=0, vmax=3)
    axes[5].set_title('Clase Dominante', fontsize=14, fontweight='bold')
    axes[5].axis('off')

    # Leyenda para clase dominante
    patches = [plt.Rectangle((0,0),1,1, facecolor=c) for c in colors]
    axes[5].legend(patches, class_names, loc='lower right', fontsize=10)

    plt.suptitle('Mapa de Proporciones de Cobertura Terrestre',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figura guardada en: {save_path}")

    plt.show()


def visualizar_histogramas(proportions_map, save_path=None):
    """
    Visualiza histogramas de las proporciones por clase.
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib no disponible")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
    colors = ['#2E7D32', '#8B4513', '#1565C0', '#424242']

    for i, (name, color) in enumerate(zip(class_names, colors)):
        data = proportions_map[:, :, i].flatten()

        axes[i].hist(data, bins=50, color=color, alpha=0.7, edgecolor='white')
        axes[i].set_xlabel('Proporción', fontsize=12)
        axes[i].set_ylabel('Frecuencia', fontsize=12)
        axes[i].set_title(f'{name}', fontsize=14, fontweight='bold')
        axes[i].axvline(data.mean(), color='red', linestyle='--',
                        label=f'Media: {data.mean():.2%}')
        axes[i].legend()
        axes[i].set_xlim(0, 1)

    plt.suptitle('Distribución de Proporciones por Clase',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figura guardada en: {save_path}")

    plt.show()


def visualizar_perfil(proportions_map, row=None, save_path=None):
    """
    Visualiza un perfil (transecto) de proporciones.

    Args:
        proportions_map: numpy array de shape (H, W, 4)
        row: índice de fila para el perfil (None = fila central)
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib no disponible")
        return

    if row is None:
        row = proportions_map.shape[0] // 2

    fig, ax = plt.subplots(figsize=(14, 6))

    class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
    colors = ['#2E7D32', '#8B4513', '#1565C0', '#424242']

    x = np.arange(proportions_map.shape[1])

    # Stacked area plot
    ax.stackplot(x,
                 proportions_map[row, :, 0],
                 proportions_map[row, :, 1],
                 proportions_map[row, :, 2],
                 proportions_map[row, :, 3],
                 labels=class_names,
                 colors=colors,
                 alpha=0.8)

    ax.set_xlabel('Posición (píxeles)', fontsize=12)
    ax.set_ylabel('Proporción', fontsize=12)
    ax.set_title(f'Perfil de Proporciones (Fila {row})',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.set_xlim(0, len(x)-1)
    ax.set_ylim(0, 1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figura guardada en: {save_path}")

    plt.show()


def comparar_prediccion_vs_real(pred_map, real_map, save_path=None):
    """
    Compara predicciones con valores reales (si están disponibles).
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib no disponible")
        return

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
    cmaps = ['Greens', 'YlOrBr', 'Blues', 'Greys']

    for i, (name, cmap) in enumerate(zip(class_names, cmaps)):
        # Real
        im1 = axes[0, i].imshow(real_map[:, :, i], cmap=cmap, vmin=0, vmax=1)
        axes[0, i].set_title(f'{name}\n(Real)')
        axes[0, i].axis('off')

        # Predicción
        im2 = axes[1, i].imshow(pred_map[:, :, i], cmap=cmap, vmin=0, vmax=1)
        axes[1, i].set_title(f'{name}\n(Predicción)')
        axes[1, i].axis('off')

    plt.suptitle('Comparación: Real vs Predicción', fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.show()

    # Calcular métricas
    mse = np.mean((pred_map - real_map) ** 2)
    mae = np.mean(np.abs(pred_map - real_map))

    ss_res = np.sum((real_map - pred_map) ** 2)
    ss_tot = np.sum((real_map - real_map.mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    print(f"\nMétricas de comparación:")
    print(f"  R² Score: {r2:.4f}")
    print(f"  MSE:      {mse:.6f}")
    print(f"  MAE:      {mae:.6f}")


def main():
    print("="*60)
    print("DEMOSTRACIÓN DE VISUALIZACIÓN HACK")
    print("="*60)

    if not HAS_MATPLOTLIB:
        print("\nError: matplotlib es necesario para este ejemplo.")
        print("Instalar con: pip install matplotlib")
        return

    # Crear datos sintéticos
    print("\nGenerando mapa de proporciones sintético...")
    proportions = crear_mapa_sintetico(size=100)

    print(f"Forma del mapa: {proportions.shape}")
    print(f"Verificando suma = 1: {proportions.sum(axis=-1).mean():.4f}")

    # Estadísticas
    class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
    print("\nEstadísticas por clase:")
    for i, name in enumerate(class_names):
        data = proportions[:, :, i]
        print(f"  {name:12s}: min={data.min():.2%}, "
              f"max={data.max():.2%}, mean={data.mean():.2%}")

    # Visualizaciones
    print("\n--- Visualización 1: Mapa de proporciones ---")
    visualizar_proporciones(proportions, save_path='demo_proporciones.png')

    print("\n--- Visualización 2: Histogramas ---")
    visualizar_histogramas(proportions, save_path='demo_histogramas.png')

    print("\n--- Visualización 3: Perfil ---")
    visualizar_perfil(proportions, save_path='demo_perfil.png')

    # Simular comparación pred vs real
    print("\n--- Visualización 4: Comparación pred vs real ---")
    # Agregar ruido para simular predicción
    pred_simulada = proportions + np.random.normal(0, 0.05, proportions.shape)
    pred_simulada = np.clip(pred_simulada, 0, 1)
    # Renormalizar
    pred_simulada = pred_simulada / pred_simulada.sum(axis=-1, keepdims=True)

    comparar_prediccion_vs_real(pred_simulada, proportions,
                                save_path='demo_comparacion.png')

    print("\n" + "="*60)
    print("Visualizaciones completadas")
    print("="*60)


if __name__ == '__main__':
    main()
