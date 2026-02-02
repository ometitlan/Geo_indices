"""
Ejemplo 2: Inferencia sobre Imágenes GeoTIFF
=============================================

Este script muestra cómo usar un modelo entrenado para
generar mapas de proporciones de cobertura terrestre.

Uso:
    python examples/02_inferencia_imagen.py --image ruta/imagen.tif --checkpoint modelo.pt
"""

import argparse
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.deepset import DeepSetModel

# Intentar importar rasterio (necesario para GeoTIFF)
try:
    import rasterio
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("Advertencia: rasterio no instalado. Usando modo simulación.")


class HACKPredictor:
    """
    Clase para realizar inferencia con el modelo HACK.
    """

    def __init__(self, checkpoint_path, device=None):
        """
        Inicializa el predictor.

        Args:
            checkpoint_path: Ruta al archivo .pt del modelo
            device: Dispositivo ('cuda', 'cpu', o None para auto)
        """
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        print(f"Dispositivo: {self.device}")

        # Cargar checkpoint
        print(f"Cargando modelo desde: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Crear modelo
        self.model = DeepSetModel(
            backbone='resnet18',
            input_channels=4,
            num_classes=4
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        # Información del checkpoint
        if 'best_val_r2' in checkpoint:
            print(f"R² del modelo: {checkpoint['best_val_r2']:.4f}")
        if 'epoch' in checkpoint:
            print(f"Época: {checkpoint['epoch']}")

        # Nombres de clases
        self.class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']

    def predict_patch(self, patch):
        """
        Predice proporciones para un único patch.

        Args:
            patch: numpy array de shape (channels, height, width)

        Returns:
            numpy array de shape (4,) con proporciones
        """
        # Normalizar si es necesario
        if patch.max() > 1.0:
            patch = patch / 255.0

        # Convertir a tensor: (1, 1, C, H, W)
        patch_tensor = torch.from_numpy(patch).float()
        patch_tensor = patch_tensor.unsqueeze(0).unsqueeze(0).to(self.device)
        mask = torch.ones(1, 1).to(self.device)

        with torch.no_grad():
            proportions = self.model(patch_tensor, mask)

        return proportions[0].cpu().numpy()

    def predict_bag(self, patches):
        """
        Predice proporciones para un bag de patches.

        Args:
            patches: numpy array de shape (n_patches, channels, height, width)

        Returns:
            numpy array de shape (4,) con proporciones agregadas
        """
        # Normalizar
        if patches.max() > 1.0:
            patches = patches / 255.0

        # Convertir a tensor: (1, n_patches, C, H, W)
        patches_tensor = torch.from_numpy(patches).float()
        patches_tensor = patches_tensor.unsqueeze(0).to(self.device)
        mask = torch.ones(1, patches.shape[0]).to(self.device)

        with torch.no_grad():
            proportions = self.model(patches_tensor, mask)

        return proportions[0].cpu().numpy()

    def predict_image(self, image_path, patch_size=32, stride=None, verbose=True):
        """
        Genera mapa de proporciones para una imagen GeoTIFF completa.

        Args:
            image_path: Ruta al archivo GeoTIFF
            patch_size: Tamaño de cada patch (default: 32)
            stride: Paso entre patches (default: patch_size, sin overlap)
            verbose: Mostrar progreso

        Returns:
            proportions_map: numpy array (H, W, 4)
            metadata: dict con CRS y transform
        """
        if not HAS_RASTERIO:
            raise ImportError("rasterio es necesario para procesar GeoTIFF")

        stride = stride or patch_size

        with rasterio.open(image_path) as src:
            height, width = src.height, src.width
            n_channels = src.count

            if verbose:
                print(f"Imagen: {width}x{height}, {n_channels} canales")

            # Calcular número de patches
            n_rows = (height - patch_size) // stride + 1
            n_cols = (width - patch_size) // stride + 1

            if verbose:
                print(f"Procesando {n_rows}x{n_cols} = {n_rows*n_cols} patches...")

            # Array de resultados
            proportions_map = np.zeros((n_rows, n_cols, 4), dtype=np.float32)

            for i in range(n_rows):
                for j in range(n_cols):
                    # Extraer patch
                    y = i * stride
                    x = j * stride
                    window = Window(x, y, patch_size, patch_size)
                    patch = src.read(window=window)  # (C, H, W)

                    # Seleccionar primeros 4 canales si hay más
                    if patch.shape[0] > 4:
                        patch = patch[:4]

                    # Predecir
                    proportions_map[i, j] = self.predict_patch(patch.astype(np.float32))

                if verbose and (i + 1) % 10 == 0:
                    print(f"  Progreso: {i+1}/{n_rows} filas")

            metadata = {
                'crs': src.crs,
                'transform': src.transform,
                'width': width,
                'height': height,
                'patch_size': patch_size,
                'stride': stride
            }

        if verbose:
            print("Procesamiento completado.")

        return proportions_map, metadata

    def print_proportions(self, proportions):
        """Imprime proporciones de forma legible."""
        print("\nProporciones de cobertura:")
        for i, (name, prop) in enumerate(zip(self.class_names, proportions)):
            bar = '█' * int(prop * 30)
            print(f"  {name:12s}: {prop:6.2%} {bar}")


def demo_con_datos_simulados():
    """
    Demostración usando datos simulados (sin necesidad de archivos reales).
    """
    print("\n" + "="*60)
    print("DEMOSTRACIÓN CON DATOS SIMULADOS")
    print("="*60)

    # Crear modelo sin checkpoint (solo para demo de arquitectura)
    print("\nCreando modelo...")
    model = DeepSetModel(
        backbone='resnet18',
        pretrained=True,
        input_channels=4,
        num_classes=4
    )
    model.eval()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Simular un patch
    print("\n--- Predicción de un patch individual ---")
    patch = np.random.rand(4, 32, 32).astype(np.float32)
    patch_tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
    mask = torch.ones(1, 1).to(device)

    with torch.no_grad():
        pred = model(patch_tensor, mask)

    class_names = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
    print("Proporciones predichas:")
    for name, p in zip(class_names, pred[0].cpu().numpy()):
        print(f"  {name:12s}: {p:.2%}")

    # Simular un bag de patches
    print("\n--- Predicción de un bag (16 patches) ---")
    bag = np.random.rand(16, 4, 32, 32).astype(np.float32)
    bag_tensor = torch.from_numpy(bag).unsqueeze(0).to(device)
    mask = torch.ones(1, 16).to(device)

    with torch.no_grad():
        pred = model(bag_tensor, mask)

    print("Proporciones predichas:")
    for name, p in zip(class_names, pred[0].cpu().numpy()):
        print(f"  {name:12s}: {p:.2%}")

    # Demostrar invariancia a permutaciones
    print("\n--- Verificación de invariancia a permutaciones ---")
    perm = torch.randperm(16)
    bag_permuted = bag_tensor[:, perm, :, :, :]

    with torch.no_grad():
        pred_original = model(bag_tensor, mask)
        pred_permuted = model(bag_permuted, mask)

    diff = torch.abs(pred_original - pred_permuted).max().item()
    print(f"Diferencia máxima tras permutación: {diff:.2e}")
    if diff < 1e-5:
        print("✓ El modelo es invariante a permutaciones")
    else:
        print("✗ Error: el modelo no es invariante")


def main():
    parser = argparse.ArgumentParser(
        description='Inferencia con modelo HACK'
    )
    parser.add_argument('--image', type=str, help='Ruta a imagen GeoTIFF')
    parser.add_argument('--checkpoint', type=str, help='Ruta al checkpoint .pt')
    parser.add_argument('--output', type=str, help='Ruta para guardar resultado')
    parser.add_argument('--patch-size', type=int, default=32)
    parser.add_argument('--demo', action='store_true',
                        help='Ejecutar demostración con datos simulados')

    args = parser.parse_args()

    if args.demo or (not args.image and not args.checkpoint):
        demo_con_datos_simulados()
        return

    if not args.checkpoint:
        print("Error: se requiere --checkpoint")
        return

    # Crear predictor
    predictor = HACKPredictor(args.checkpoint)

    if args.image:
        # Procesar imagen
        proportions_map, metadata = predictor.predict_image(
            args.image,
            patch_size=args.patch_size
        )

        # Mostrar estadísticas
        print("\nEstadísticas del mapa de proporciones:")
        for i, name in enumerate(predictor.class_names):
            mean_prop = proportions_map[:, :, i].mean()
            print(f"  {name:12s}: {mean_prop:.2%} promedio")

        # Guardar si se especifica
        if args.output:
            np.save(args.output, proportions_map)
            print(f"\nMapa guardado en: {args.output}")
    else:
        # Demo con datos aleatorios
        print("\nDemostración con patch aleatorio:")
        patch = np.random.rand(4, 32, 32).astype(np.float32)
        proportions = predictor.predict_patch(patch)
        predictor.print_proportions(proportions)


if __name__ == '__main__':
    main()
