"""
Visualización de datos GEE para HACK Spectral Unmixing
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("Instala rasterio: pip install rasterio")

# Rutas
PROJECT_ROOT = Path(r"C:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig\hack_spectral_unmixing\hack_spectral_unmixing")
GEE_DIR = PROJECT_ROOT / "data" / "raw" / "gee_exports"

def visualize_all():
    """Visualiza las 3 imágenes de GEE."""

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Datos GEE - Sistema HACK Spectral Unmixing', fontsize=14, fontweight='bold')

    # 1. Sentinel-2 (RGB: B4, B3, B2)
    s2_path = list(GEE_DIR.glob("sentinel*.tif"))[0] if list(GEE_DIR.glob("sentinel*.tif")) else None
    if s2_path and HAS_RASTERIO:
        with rasterio.open(s2_path) as src:
            # Leer bandas RGB (B4=Red, B3=Green, B2=Blue están en posiciones 2,1,0)
            r = src.read(3)  # B4 - Red
            g = src.read(2)  # B3 - Green
            b = src.read(1)  # B2 - Blue

            # Normalizar para visualización
            rgb = np.stack([r, g, b], axis=-1)
            rgb = np.clip(rgb / 3000, 0, 1)  # Sentinel-2 típicamente 0-3000

            # Submuestrear para visualización rápida
            step = max(1, rgb.shape[0] // 1000)
            rgb_small = rgb[::step, ::step]

            axes[0].imshow(rgb_small)
            axes[0].set_title(f'Sentinel-2 RGB\n{s2_path.name}\n{src.width}x{src.height} px, {src.count} bandas')
            axes[0].axis('off')
            print(f"Sentinel-2: {src.width}x{src.height}, {src.count} bandas")
    else:
        axes[0].text(0.5, 0.5, 'Sentinel-2\nNo encontrado', ha='center', va='center')
        axes[0].axis('off')

    # 2. NLCD (4 clases)
    nlcd_path = list(GEE_DIR.glob("nlcd*.tif"))[0] if list(GEE_DIR.glob("nlcd*.tif")) else None
    if nlcd_path and HAS_RASTERIO:
        with rasterio.open(nlcd_path) as src:
            nlcd = src.read(1)

            # Colores para 4 clases
            colors = {
                0: [34, 139, 34],    # Vegetación - Verde
                1: [139, 69, 19],    # Suelo - Marrón
                2: [30, 144, 255],   # Agua - Azul
                3: [128, 128, 128]   # Urbano - Gris
            }

            # Crear imagen RGB
            rgb_nlcd = np.zeros((*nlcd.shape, 3), dtype=np.uint8)
            for cls, color in colors.items():
                mask = nlcd == cls
                rgb_nlcd[mask] = color

            # Submuestrear
            step = max(1, rgb_nlcd.shape[0] // 1000)
            rgb_small = rgb_nlcd[::step, ::step]

            axes[1].imshow(rgb_small)
            axes[1].set_title(f'NLCD 4 Clases\n{nlcd_path.name}\n{src.width}x{src.height} px')
            axes[1].axis('off')

            # Contar clases
            unique, counts = np.unique(nlcd, return_counts=True)
            class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
            print(f"\nNLCD Distribución:")
            for u, c in zip(unique, counts):
                if u < 4:
                    pct = 100 * c / nlcd.size
                    print(f"  {class_names[u]}: {pct:.1f}%")
    else:
        axes[1].text(0.5, 0.5, 'NLCD\nNo encontrado', ha='center', va='center')
        axes[1].axis('off')

    # 3. NAIP (RGB)
    naip_path = list(GEE_DIR.glob("naip*.tif"))[0] if list(GEE_DIR.glob("naip*.tif")) else None
    if naip_path and HAS_RASTERIO:
        with rasterio.open(naip_path) as src:
            # NAIP tiene R, G, B, NIR
            r = src.read(1)
            g = src.read(2)
            b = src.read(3)

            rgb = np.stack([r, g, b], axis=-1)

            # Submuestrear mucho (NAIP es muy grande)
            step = max(1, rgb.shape[0] // 800)
            rgb_small = rgb[::step, ::step]

            axes[2].imshow(rgb_small)
            axes[2].set_title(f'NAIP RGB (1m)\n{naip_path.name}\n{src.width}x{src.height} px, {src.count} bandas')
            axes[2].axis('off')
            print(f"\nNAIP: {src.width}x{src.height}, {src.count} bandas")
    else:
        axes[2].text(0.5, 0.5, 'NAIP\nNo encontrado', ha='center', va='center')
        axes[2].axis('off')

    plt.tight_layout()

    # Guardar figura
    output_path = PROJECT_ROOT / "visualizacion_datos_gee.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualizacion guardada en: {output_path}")

    plt.show()

if __name__ == "__main__":
    visualize_all()
