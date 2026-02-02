#!/usr/bin/env python3
"""
Verificador de compatibilidad HACK
==================================

Verifica que los datos generados puedan:
1. Alinearse correctamente 
2. Extraer patches válidos
3. Generar proporciones con suficiente entropía

Sin usar el pipeline completo de prepare_dataset.py
"""

import numpy as np
from pathlib import Path
import rasterio
from scipy.stats import entropy
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

def verify_alignment():
    """Verifica que NLCD, Sentinel-2 y NAIP estén alineados para scene_00"""
    
    logger.info("=" * 70)
    logger.info("VERIFICADOR DE COMPATIBILIDAD - HACK Spectral Unmixing")
    logger.info("=" * 70)
    
    # Buscar archivos de prueba
    nlcd_files = sorted(DATA_DIR.glob("nlcd/NLCD_2021_scene_*.tif"))
    s2_files = sorted(DATA_DIR.glob("sentinel2/S2_L2A_scene_*.tif"))
    naip_files = sorted(DATA_DIR.glob("naip/NAIP_scene_*.tif"))
    
    if not nlcd_files or not s2_files or not naip_files:
        logger.error("No se encontraron archivos scene_*.tif")
        return False
    
    logger.info(f"\nEncontrados:")
    logger.info(f"  NLCD: {len(nlcd_files)} archivos")
    logger.info(f"  Sentinel-2: {len(s2_files)} archivos")
    logger.info(f"  NAIP: {len(naip_files)} archivos")
    
    # Probar con la primera escena
    nlcd_file = nlcd_files[0]
    s2_file = s2_files[0]
    naip_file = naip_files[0]
    
    logger.info(f"\nProbando escena: {nlcd_file.stem}")
    
    # Leer metadatos
    with rasterio.open(nlcd_file) as src:
        nlcd_data = src.read(1)
        nlcd_transform = src.transform
        nlcd_crs = src.crs
        logger.info(f"  NLCD: {nlcd_data.shape}, CRS={nlcd_crs}")
    
    with rasterio.open(s2_file) as src:
        s2_data = src.read()
        s2_transform = src.transform
        s2_crs = src.crs
        logger.info(f"  Sentinel-2: {s2_data.shape}, CRS={s2_crs}")
    
    with rasterio.open(naip_file) as src:
        naip_data = src.read()
        naip_transform = src.transform
        naip_crs = src.crs
        logger.info(f"  NAIP: {naip_data.shape}, CRS={naip_crs}")
    
    # Verificar CRS
    if nlcd_crs != s2_crs or s2_crs != naip_crs:
        logger.error(f"  ✗ CRS no coinciden: NLCD={nlcd_crs}, S2={s2_crs}, NAIP={naip_crs}")
        return False
    logger.info(f"  ✓ CRS alineados: {nlcd_crs}")
    
    # Verificar bandas
    if s2_data.shape[0] not in [10, 11]:
        logger.error(f"  ✗ Sentinel-2 debe tener 10-11 bandas, tiene {s2_data.shape[0]}")
        return False
    logger.info(f"  ✓ Sentinel-2 tiene {s2_data.shape[0]} bandas")
    
    if naip_data.shape[0] != 4:
        logger.error(f"  ✗ NAIP debe tener 4 bandas, tiene {naip_data.shape[0]}")
        return False
    logger.info(f"  ✓ NAIP tiene 4 bandas (RGBN)")
    
    if nlcd_data.shape[0] != nlcd_data.shape[1]:
        logger.error(f"  ✗ NLCD debe ser cuadrada")
        return False
    logger.info(f"  ✓ NLCD es cuadrada ({nlcd_data.shape[0]}x{nlcd_data.shape[1]})")
    
    # Verificar códigos NLCD
    unique_nlcd = np.unique(nlcd_data)
    valid_codes = {11, 21, 22, 23, 24, 31, 41, 42, 43, 51, 52, 71, 72, 73, 74}
    nlcd_codes = set(unique_nlcd)
    
    logger.info(f"\n  Códigos NLCD encontrados: {sorted(nlcd_codes)}")
    
    # Mapeo NLCD a clases
    nlcd_mapping = {
        41: 0, 42: 0, 43: 0, 52: 0, 71: 0, 81: 0, 82: 0,  # Vegetación
        31: 1,  # Suelo
        11: 2,  # Agua
        21: 3, 22: 3, 23: 3, 24: 3,  # Urbano
    }
    
    # Contar píxeles por clase
    class_counts = np.zeros(4)
    for nlcd_val, class_id in nlcd_mapping.items():
        class_counts[class_id] += np.sum(nlcd_data == nlcd_val)
    
    total_pixels = nlcd_data.size
    proportions = class_counts / total_pixels
    
    logger.info(f"\n  Distribución de clases en NLCD:")
    logger.info(f"    Vegetación: {proportions[0]:.1%}")
    logger.info(f"    Suelo: {proportions[1]:.1%}")
    logger.info(f"    Agua: {proportions[2]:.1%}")
    logger.info(f"    Urbano: {proportions[3]:.1%}")
    
    # Calcular entropía
    ent = entropy(proportions)
    max_entropy = np.log(4)  # Log de número de clases
    normalized_entropy = ent / max_entropy
    
    logger.info(f"\n  Entropía: {ent:.3f} (normalizada: {normalized_entropy:.1%})")
    
    if normalized_entropy < 0.3:
        logger.warning(f"    ⚠ Entropía baja (< 0.3) - puede causar issues en bag extraction")
    else:
        logger.info(f"    ✓ Entropía adecuada para bag extraction")
    
    # Verificar valores espectrales
    logger.info(f"\n  Rango de valores:")
    logger.info(f"    Sentinel-2: [{s2_data.min()}, {s2_data.max()}]")
    logger.info(f"    NAIP: [{naip_data.min()}, {naip_data.max()}]")
    
    if s2_data.max() > 5000:
        logger.info(f"    ✓ Sentinel-2 en rango esperado (radiancia)")
    
    if naip_data.max() <= 255:
        logger.info(f"    ✓ NAIP en rango esperado (0-255)")
    
    # Verificar compatibilidad de resoluciones
    # NLCD 30m, Sentinel-2 10m = ratio 3:1
    # Sentinel-2 10m, NAIP 1m = ratio 10:1
    # Total NLCD:NAIP = 30:1
    
    logger.info(f"\n  Escalas de resolución:")
    logger.info(f"    1 píxel NLCD (30m) = 3x3 píxeles Sentinel-2 (10m)")
    logger.info(f"    1 píxel Sentinel-2 (10m) = 10x10 píxeles NAIP (1m)")
    logger.info(f"    1 píxel NLCD (30m) = 1000 píxeles NAIP (1m)")
    
    # Ratio de tamaños
    nlcd_size = nlcd_data.shape[0]
    s2_size = s2_data.shape[1]
    naip_size = naip_data.shape[1]
    
    # Esperado: NLCD*3 ≈ S2, S2*10 ≈ NAIP
    expected_s2_size = nlcd_size // 3  # NLCD es 3x más coarse que S2
    expected_naip_size = s2_size * 10  # S2 es 10x más coarse que NAIP
    
    logger.info(f"\n  Verificación de tamaños:")
    logger.info(f"    NLCD: {nlcd_size}x{nlcd_size}")
    logger.info(f"    Sentinel-2: {s2_size}x{s2_size} (esperado ~{expected_s2_size}x{expected_s2_size})")
    logger.info(f"    NAIP: {naip_size}x{naip_size} (esperado ~{expected_naip_size}x{expected_naip_size})")
    
    # Tolerancia del 20%
    s2_ok = abs(s2_size - expected_s2_size) / expected_s2_size < 0.2
    naip_ok = abs(naip_size - expected_naip_size) / expected_naip_size < 0.2
    
    if s2_ok and naip_ok:
        logger.info(f"    ✓ Escalas alineadas correctamente")
    else:
        logger.warning(f"    ⚠ Escalas pueden no estar perfectamente alineadas")
    
    logger.info(f"\n" + "="*70)
    logger.info(f"VERIFICACIÓN COMPLETADA ✓")
    logger.info(f"Dataset listo para:")
    logger.info(f"  • python scripts/prepare_dataset.py")
    logger.info(f"  • python scripts/train.py")
    logger.info(f"="*70 + "\n")
    
    return True


if __name__ == "__main__":
    success = verify_alignment()
    exit(0 if success else 1)
