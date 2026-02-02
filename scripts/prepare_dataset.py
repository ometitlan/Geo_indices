"""
Preprocesamiento de Datos - Sistema HACK
=========================================

Extrae bags de patches desde imágenes Sentinel-2 y NAIP.

Pipeline:
1. Cargar tiles de Sentinel-2 y NAIP alineados
2. Para cada píxel de Sentinel-2:
   - Extraer sub-píxeles NAIP correspondientes
   - Agrupar en patches
   - Calcular proporciones desde NLCD o unmixing
3. Guardar como archivos .npz

Uso:
    python prepare_dataset.py --sentinel path/to/sentinel.tif \
                              --naip path/to/naip.tif \
                              --nlcd path/to/nlcd.tif \
                              --output data/processed/
"""

import os
import argparse
import json
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from tqdm import tqdm

try:
    import rasterio
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("Warning: rasterio not installed. Some features won't work.")


@dataclass
class ProcessingConfig:
    """Configuración para preprocesamiento."""
    patch_size: int = 32
    sentinel_resolution: float = 10.0  # metros
    naip_resolution: float = 1.0  # metros
    min_patches_per_bag: int = 16
    min_entropy: float = 0.3
    num_classes: int = 4

    # Si True, NLCD ya está remapeado a 4 clases (0-3) desde GEE
    nlcd_pre_remapped: bool = True

    # Mapeo NLCD a clases (solo se usa si nlcd_pre_remapped=False)
    nlcd_mapping: Dict[int, int] = None

    def __post_init__(self):
        if self.nlcd_mapping is None:
            self.nlcd_mapping = {
                # Vegetación (clase 0)
                41: 0, 42: 0, 43: 0, 52: 0, 71: 0, 81: 0, 82: 0,
                # Suelo (clase 1)
                31: 1,
                # Agua (clase 2)
                11: 2,
                # Urbano (clase 3)
                21: 3, 22: 3, 23: 3, 24: 3,
                # Ignorar
                12: -1, 90: -1, 95: -1
            }


def compute_proportions_from_nlcd(
    nlcd_patch: np.ndarray,
    nlcd_mapping: Dict[int, int],
    num_classes: int,
    pre_remapped: bool = True
) -> np.ndarray:
    """
    Calcula proporciones de clases desde un patch de NLCD.

    Args:
        nlcd_patch: Array 2D con códigos NLCD o clases pre-mapeadas
        nlcd_mapping: Diccionario {nlcd_code: class_id} (solo si pre_remapped=False)
        num_classes: Número de clases (4 para HACK)
        pre_remapped: Si True, nlcd_patch ya contiene clases 0-3

    Returns:
        proportions: Array de proporciones (num_classes,)
    """
    if pre_remapped:
        # NLCD ya está remapeado a 4 clases desde GEE (0=Veg, 1=Suelo, 2=Agua, 3=Urbano)
        class_map = nlcd_patch.astype(int)
        valid_mask = (class_map >= 0) & (class_map < num_classes)
    else:
        # Mapear códigos NLCD originales a clases
        class_map = np.full_like(nlcd_patch, -1)
        for nlcd_code, class_id in nlcd_mapping.items():
            class_map[nlcd_patch == nlcd_code] = class_id
        valid_mask = class_map >= 0

    # Contar píxeles por clase (excluyendo inválidos)
    counts = np.zeros(num_classes)

    for c in range(num_classes):
        counts[c] = np.sum(class_map[valid_mask] == c)

    # Normalizar a proporciones
    total = counts.sum()
    if total > 0:
        proportions = counts / total
    else:
        proportions = np.ones(num_classes) / num_classes

    return proportions


def compute_entropy(proportions: np.ndarray) -> float:
    """Calcula entropía de una distribución de proporciones."""
    # Evitar log(0)
    p = proportions + 1e-10
    p = p / p.sum()
    return -np.sum(p * np.log(p))


def extract_patches_from_naip(
    naip_data: np.ndarray,
    row_start: int,
    col_start: int,
    sentinel_size: int,
    patch_size: int = 32,
    stride: int = 32
) -> List[np.ndarray]:
    """
    Extrae patches de NAIP correspondientes a un píxel de Sentinel.
    
    Args:
        naip_data: Array de imagen NAIP (C, H, W)
        row_start, col_start: Esquina superior izquierda del píxel Sentinel en coords NAIP
        sentinel_size: Tamaño del píxel Sentinel en píxeles NAIP
        patch_size: Tamaño de cada patch
        stride: Stride entre patches
    
    Returns:
        List de patches (cada uno de forma (C, patch_size, patch_size))
    """
    patches = []
    
    for r in range(0, sentinel_size - patch_size + 1, stride):
        for c in range(0, sentinel_size - patch_size + 1, stride):
            r_abs = row_start + r
            c_abs = col_start + c
            
            # Verificar límites
            if (r_abs + patch_size <= naip_data.shape[1] and 
                c_abs + patch_size <= naip_data.shape[2]):
                
                patch = naip_data[:, r_abs:r_abs+patch_size, c_abs:c_abs+patch_size]
                
                # Verificar que el patch no esté vacío/corrupto
                if not np.all(patch == 0) and not np.any(np.isnan(patch)):
                    patches.append(patch)
    
    return patches


class DatasetBuilder:
    """Construye el dataset de bags."""
    
    def __init__(self, config: ProcessingConfig, output_dir: str):
        self.config = config
        self.output_dir = Path(output_dir)
        
        # Crear directorios
        (self.output_dir / "bags").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "splits").mkdir(parents=True, exist_ok=True)
        
        self.bag_count = 0
        self.metadata = {
            'config': {
                'patch_size': config.patch_size,
                'sentinel_resolution': config.sentinel_resolution,
                'naip_resolution': config.naip_resolution,
                'num_classes': config.num_classes
            },
            'bags': []
        }
    
    def process_tile(
        self,
        naip_path: str,
        nlcd_path: str,
        sentinel_bounds: Optional[Tuple] = None
    ):
        """
        Procesa un tile de NAIP/NLCD y extrae bags.
        
        Args:
            naip_path: Ruta a imagen NAIP
            nlcd_path: Ruta a imagen NLCD
            sentinel_bounds: (row_start, row_end, col_start, col_end) opcional
        """
        if not HAS_RASTERIO:
            raise ImportError("rasterio is required for processing real data")
        
        # Cargar datos
        with rasterio.open(naip_path) as naip_src:
            naip_data = naip_src.read()  # (C, H, W)
            naip_transform = naip_src.transform
        
        with rasterio.open(nlcd_path) as nlcd_src:
            nlcd_data = nlcd_src.read(1)  # (H, W)
        
        # Calcular tamaño del píxel Sentinel en píxeles NAIP
        scale_factor = int(self.config.sentinel_resolution / self.config.naip_resolution)
        
        # Iterar sobre "píxeles Sentinel" virtuales
        n_rows = naip_data.shape[1] // scale_factor
        n_cols = naip_data.shape[2] // scale_factor
        
        print(f"Processing {n_rows} x {n_cols} Sentinel pixels...")
        
        for i in tqdm(range(n_rows)):
            for j in range(n_cols):
                # Coordenadas en NAIP
                r_start = i * scale_factor
                c_start = j * scale_factor
                
                # Extraer patches
                patches = extract_patches_from_naip(
                    naip_data,
                    r_start, c_start,
                    scale_factor,
                    self.config.patch_size
                )
                
                if len(patches) < self.config.min_patches_per_bag:
                    continue
                
                # Calcular proporciones desde NLCD
                nlcd_region = nlcd_data[r_start:r_start+scale_factor,
                                       c_start:c_start+scale_factor]

                proportions = compute_proportions_from_nlcd(
                    nlcd_region,
                    self.config.nlcd_mapping,
                    self.config.num_classes,
                    pre_remapped=self.config.nlcd_pre_remapped
                )
                
                # Filtrar por entropía
                entropy = compute_entropy(proportions)
                if entropy < self.config.min_entropy:
                    continue
                
                # Guardar bag
                self._save_bag(patches, proportions, (i, j))
        
        # Guardar metadata
        self._save_metadata()
    
    def _save_bag(
        self,
        patches: List[np.ndarray],
        proportions: np.ndarray,
        location: Tuple[int, int]
    ):
        """Guarda un bag como archivo .npz."""
        bag_id = f"bag_{self.bag_count:06d}"
        
        patches_array = np.stack(patches, axis=0)  # (N, C, H, W)
        
        np.savez(
            self.output_dir / "bags" / f"{bag_id}.npz",
            patches=patches_array,
            proportions=proportions
        )
        
        self.metadata['bags'].append({
            'id': bag_id,
            'num_patches': len(patches),
            'location': location,
            'proportions': proportions.tolist()
        })
        
        self.bag_count += 1
    
    def _save_metadata(self):
        """Guarda metadata del dataset."""
        self.metadata['total_bags'] = self.bag_count
        
        with open(self.output_dir / "metadata.json", 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def create_splits(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42
    ):
        """Crea splits de train/val/test."""
        np.random.seed(seed)
        
        bag_ids = [b['id'] for b in self.metadata['bags']]
        np.random.shuffle(bag_ids)
        
        n_total = len(bag_ids)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        splits = {
            'train': bag_ids[:n_train],
            'val': bag_ids[n_train:n_train+n_val],
            'test': bag_ids[n_train+n_val:]
        }
        
        for split_name, ids in splits.items():
            with open(self.output_dir / "splits" / f"{split_name}.txt", 'w') as f:
                f.write('\n'.join(ids))
            print(f"{split_name}: {len(ids)} bags")


def create_synthetic_dataset(
    output_dir: str,
    num_bags: int = 1000,
    config: ProcessingConfig = None
):
    """
    Crea un dataset sintético para testing.
    
    Útil cuando no tienes acceso a datos reales de Sentinel/NAIP.
    """
    if config is None:
        config = ProcessingConfig()
    
    output_dir = Path(output_dir)
    (output_dir / "bags").mkdir(parents=True, exist_ok=True)
    (output_dir / "splits").mkdir(parents=True, exist_ok=True)
    
    print(f"Creating synthetic dataset with {num_bags} bags...")
    
    np.random.seed(42)
    
    # Colores base por clase
    class_colors = np.array([
        [0.2, 0.6, 0.2, 0.8],  # Vegetación
        [0.6, 0.4, 0.2, 0.5],  # Suelo
        [0.1, 0.2, 0.7, 0.3],  # Agua
        [0.5, 0.5, 0.5, 0.4],  # Urbano
    ])
    
    metadata = {
        'config': {
            'patch_size': config.patch_size,
            'num_classes': config.num_classes,
            'synthetic': True
        },
        'bags': []
    }
    
    for bag_idx in tqdm(range(num_bags)):
        # Proporciones aleatorias
        proportions = np.random.dirichlet(np.ones(config.num_classes))
        
        # Número de patches
        n_patches = np.random.randint(config.min_patches_per_bag, 65)
        
        # Asignar clases
        class_counts = np.round(proportions * n_patches).astype(int)
        class_counts[np.argmax(class_counts)] += n_patches - class_counts.sum()
        
        # Generar patches
        patches = []
        for c in range(config.num_classes):
            for _ in range(class_counts[c]):
                color = class_colors[c]
                patch = np.ones((4, config.patch_size, config.patch_size)) * \
                        color.reshape(-1, 1, 1)
                patch += np.random.randn(4, config.patch_size, config.patch_size) * 0.1
                patch = np.clip(patch, 0, 1).astype(np.float32)
                patches.append(patch)
        
        np.random.shuffle(patches)
        
        # Recalcular proporciones exactas
        actual_proportions = class_counts / n_patches
        
        # Guardar
        bag_id = f"bag_{bag_idx:06d}"
        np.savez(
            output_dir / "bags" / f"{bag_id}.npz",
            patches=np.stack(patches),
            proportions=actual_proportions.astype(np.float32)
        )
        
        metadata['bags'].append({
            'id': bag_id,
            'num_patches': n_patches,
            'proportions': actual_proportions.tolist()
        })
    
    # Guardar metadata
    metadata['total_bags'] = num_bags
    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Crear splits
    bag_ids = [b['id'] for b in metadata['bags']]
    np.random.shuffle(bag_ids)
    
    n_train = int(num_bags * 0.7)
    n_val = int(num_bags * 0.15)
    
    splits = {
        'train': bag_ids[:n_train],
        'val': bag_ids[n_train:n_train+n_val],
        'test': bag_ids[n_train+n_val:]
    }
    
    for split_name, ids in splits.items():
        with open(output_dir / "splits" / f"{split_name}.txt", 'w') as f:
            f.write('\n'.join(ids))
        print(f"{split_name}: {len(ids)} bags")
    
    print(f"Dataset saved to {output_dir}")


def find_gee_data(data_root: Path) -> Dict[str, Path]:
    """
    Busca automáticamente los datos exportados de GEE.

    Args:
        data_root: Directorio raíz del proyecto

    Returns:
        Dict con rutas a sentinel2, naip, nlcd
    """
    raw_dir = data_root / "data" / "raw"

    paths = {
        "naip": raw_dir / "naip" / "naip_subregion.tif",
        "nlcd": raw_dir / "nlcd" / "nlcd_4classes.tif",
        "sentinel2": raw_dir / "sentinel2" / "sentinel2_mosaic.tif",
    }

    found = {}
    for name, path in paths.items():
        if path.exists():
            found[name] = path
            print(f"  [OK] {name}: {path}")
        else:
            print(f"  [--] {name}: No encontrado en {path}")

    return found


def main():
    parser = argparse.ArgumentParser(
        description="Prepare HACK dataset from GEE exports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Auto-detectar datos de GEE en estructura del proyecto
  python prepare_dataset.py --output data/processed

  # Especificar rutas manualmente
  python prepare_dataset.py --naip path/naip.tif --nlcd path/nlcd.tif --output data/processed

  # Crear dataset sintético para pruebas
  python prepare_dataset.py --synthetic --output data/processed
        """
    )
    parser.add_argument('--naip', type=str, help='Path to NAIP image')
    parser.add_argument('--nlcd', type=str, help='Path to NLCD image')
    parser.add_argument('--output', type=str, default='data/processed',
                        help='Output directory (default: data/processed)')
    parser.add_argument('--synthetic', action='store_true',
                        help='Create synthetic dataset instead')
    parser.add_argument('--num-bags', type=int, default=1000,
                        help='Number of synthetic bags')
    parser.add_argument('--patch-size', type=int, default=32,
                        help='Patch size')
    parser.add_argument('--raw-nlcd', action='store_true',
                        help='NLCD uses raw codes (not pre-remapped from GEE)')
    args = parser.parse_args()

    # Directorio raíz del proyecto
    project_root = Path(r"C:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig\hack_spectral_unmixing\hack_spectral_unmixing")

    # Configuración
    config = ProcessingConfig(
        patch_size=args.patch_size,
        nlcd_pre_remapped=not args.raw_nlcd
    )

    if args.synthetic:
        output_path = project_root / args.output if not Path(args.output).is_absolute() else Path(args.output)
        create_synthetic_dataset(
            str(output_path),
            num_bags=args.num_bags,
            config=config
        )
    else:
        # Auto-detectar o usar rutas proporcionadas
        if args.naip and args.nlcd:
            naip_path = Path(args.naip)
            nlcd_path = Path(args.nlcd)
        else:
            print("\nBuscando datos de GEE...")
            gee_data = find_gee_data(project_root)

            if "naip" not in gee_data or "nlcd" not in gee_data:
                print("\nError: No se encontraron datos de GEE.")
                print("Por favor:")
                print("  1. Ejecuta el script en GEE Code Editor")
                print("  2. Descarga los archivos de Google Drive")
                print("  3. Ejecuta: python scripts/download_from_gee.py --organize")
                return

            naip_path = gee_data["naip"]
            nlcd_path = gee_data["nlcd"]

        output_path = project_root / args.output if not Path(args.output).is_absolute() else Path(args.output)

        print(f"\nProcesando datos...")
        print(f"  NAIP: {naip_path}")
        print(f"  NLCD: {nlcd_path}")
        print(f"  Output: {output_path}")
        print(f"  NLCD pre-remapeado: {config.nlcd_pre_remapped}")

        builder = DatasetBuilder(config, str(output_path))
        builder.process_tile(str(naip_path), str(nlcd_path))
        builder.create_splits()


if __name__ == "__main__":
    main()
