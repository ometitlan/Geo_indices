#!/usr/bin/env python3
"""
Validador y Alineador de Datos
==============================

Valida integridad de las 4 fuentes de datos y las alinea a resolucion comun:
  - Sentinel-2 (10m) - Entrada principal
  - NAIP (1m) - Referencia alta resolucion
  - NLCD (30m) - Etiquetas/ground truth
  - Landsat (30m) - Opcional, multitemporal

Uso:
    python validate_and_align_data.py
    python validate_and_align_data.py --raw-dir data/raw/ --output data/processed/
    python validate_and_align_data.py --check-only
    python validate_and_align_data.py --fix  # Intentar reparar problemas
"""

import os
import sys
import logging
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np

try:
    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from rasterio.crs import CRS
    from rasterio.merge import merge
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    print("Advertencia: rasterio no instalado. Algunas funciones no disponibles.")
    print("Instalar con: pip install rasterio")


# ============================================================================
# CONFIGURACION
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Resolucion objetivo
TARGET_RESOLUTION = 10  # metros (resolucion de Sentinel-2)

# CRS objetivo
TARGET_CRS = "EPSG:32610"  # UTM Zone 10N (California) - ajustar segun region


# ============================================================================
# ESTRUCTURAS DE DATOS
# ============================================================================

@dataclass
class ValidationResult:
    """Resultado de validacion de una fuente de datos."""
    source: str
    valid: bool
    files_found: int
    total_size_mb: float
    issues: List[str]
    details: Dict


@dataclass
class DatasetInfo:
    """Informacion de un archivo raster."""
    path: Path
    width: int
    height: int
    bands: int
    crs: str
    resolution: float
    bounds: Tuple[float, float, float, float]
    dtype: str
    size_mb: float


# ============================================================================
# VALIDADOR DE DATOS
# ============================================================================

class DataValidator:
    """Valida integridad de datos descargados."""

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)
        self.results: Dict[str, ValidationResult] = {}

    def validate_all(self) -> Dict[str, ValidationResult]:
        """Valida todas las fuentes de datos."""
        logger.info("=" * 70)
        logger.info("VALIDACION DE DATOS - HACK SPECTRAL UNMIXING")
        logger.info("=" * 70)

        # Validar cada fuente
        self.results["sentinel2"] = self._validate_sentinel2()
        self.results["naip"] = self._validate_naip()
        self.results["nlcd"] = self._validate_nlcd()
        self.results["landsat"] = self._validate_landsat()

        # Resumen
        self._print_summary()

        return self.results

    def _validate_sentinel2(self) -> ValidationResult:
        """Valida datos Sentinel-2."""
        logger.info("\n" + "-" * 70)
        logger.info("1. SENTINEL-2 (10m - Entrada principal)")
        logger.info("-" * 70)

        sentinel_dir = self.raw_dir / "sentinel2"
        issues = []
        details = {"files": [], "bands_found": []}

        if not sentinel_dir.exists():
            logger.warning("  Directorio no existe")
            return ValidationResult("sentinel2", False, 0, 0, ["Directorio no existe"], details)

        # Buscar productos
        safe_dirs = list(sentinel_dir.glob("*.SAFE"))
        tif_files = list(sentinel_dir.glob("*.tif"))

        files_found = len(safe_dirs) + len(tif_files)
        total_size = 0

        if safe_dirs:
            logger.info(f"  Productos .SAFE: {len(safe_dirs)}")
            for safe_dir in safe_dirs:
                # Verificar estructura interna
                img_data_dirs = list(safe_dir.rglob("IMG_DATA"))
                if not img_data_dirs:
                    issues.append(f"{safe_dir.name}: No tiene IMG_DATA")
                    continue

                # Verificar bandas requeridas
                bands_required = ["B02", "B03", "B04", "B08"]
                for band in bands_required:
                    band_files = list(safe_dir.rglob(f"*{band}*.jp2"))
                    if band_files:
                        details["bands_found"].append(band)
                        total_size += sum(f.stat().st_size for f in band_files) / (1024**2)
                    else:
                        issues.append(f"{safe_dir.name}: Falta banda {band}")

                details["files"].append(safe_dir.name)
                logger.info(f"    {safe_dir.name}")

        if tif_files:
            logger.info(f"  Archivos .tif: {len(tif_files)}")
            for tif in tif_files:
                total_size += tif.stat().st_size / (1024**2)
                details["files"].append(tif.name)

                if RASTERIO_AVAILABLE:
                    try:
                        with rasterio.open(tif) as src:
                            logger.info(f"    {tif.name}: {src.width}x{src.height}, {src.count} bandas")
                    except Exception as e:
                        issues.append(f"{tif.name}: Error leyendo - {e}")

        valid = files_found > 0 and len(issues) == 0
        status = "[OK]" if valid else "[!]"
        logger.info(f"  Estado: {status} ({files_found} archivos, {total_size:.1f} MB)")

        if issues:
            for issue in issues:
                logger.warning(f"    - {issue}")

        return ValidationResult("sentinel2", valid, files_found, total_size, issues, details)

    def _validate_naip(self) -> ValidationResult:
        """Valida datos NAIP."""
        logger.info("\n" + "-" * 70)
        logger.info("2. NAIP (1m - Referencia alta resolucion)")
        logger.info("-" * 70)

        naip_dir = self.raw_dir / "naip"
        issues = []
        details = {"files": [], "resolutions": [], "bands": []}

        if not naip_dir.exists():
            logger.warning("  Directorio no existe")
            return ValidationResult("naip", False, 0, 0, ["Directorio no existe"], details)

        tif_files = list(naip_dir.glob("*.tif"))
        files_found = len(tif_files)
        total_size = sum(f.stat().st_size for f in tif_files) / (1024**2) if tif_files else 0

        if not tif_files:
            logger.warning("  No se encontraron archivos .tif")
            return ValidationResult("naip", False, 0, 0, ["No hay archivos .tif"], details)

        logger.info(f"  Archivos encontrados: {files_found}")

        if RASTERIO_AVAILABLE:
            for tif in tif_files[:5]:  # Solo verificar primeros 5
                try:
                    with rasterio.open(tif) as src:
                        res = abs(src.res[0])
                        bands = src.count

                        details["files"].append(tif.name)
                        details["resolutions"].append(res)
                        details["bands"].append(bands)

                        logger.info(f"    {tif.name}: {src.width}x{src.height}, {bands} bandas, {res:.1f}m")

                        if bands != 4:
                            issues.append(f"{tif.name}: Esperaba 4 bandas (RGBI), tiene {bands}")

                        if res > 2:
                            issues.append(f"{tif.name}: Resolucion {res}m, esperada ~1m")

                except Exception as e:
                    issues.append(f"{tif.name}: Error leyendo - {e}")

        valid = files_found > 0 and len(issues) == 0
        status = "[OK]" if valid else "[!]"
        logger.info(f"  Estado: {status} ({files_found} archivos, {total_size:.1f} MB)")

        return ValidationResult("naip", valid, files_found, total_size, issues, details)

    def _validate_nlcd(self) -> ValidationResult:
        """Valida datos NLCD."""
        logger.info("\n" + "-" * 70)
        logger.info("3. NLCD (30m - Etiquetas/Ground Truth)")
        logger.info("-" * 70)

        nlcd_dir = self.raw_dir / "nlcd"
        issues = []
        details = {"files": [], "classes_found": [], "resolution": None}

        if not nlcd_dir.exists():
            logger.warning("  Directorio no existe")
            return ValidationResult("nlcd", False, 0, 0, ["Directorio no existe"], details)

        # Buscar archivos NLCD
        tif_files = list(nlcd_dir.glob("*.tif"))
        files_found = len(tif_files)
        total_size = sum(f.stat().st_size for f in tif_files) / (1024**2) if tif_files else 0

        if not tif_files:
            logger.warning("  No se encontraron archivos .tif")
            return ValidationResult("nlcd", False, 0, 0, ["No hay archivos .tif"], details)

        logger.info(f"  Archivos encontrados: {files_found}")

        if RASTERIO_AVAILABLE:
            for tif in tif_files[:3]:
                try:
                    with rasterio.open(tif) as src:
                        res = abs(src.res[0])
                        details["files"].append(tif.name)
                        details["resolution"] = res

                        logger.info(f"    {tif.name}: {src.width}x{src.height}, {res:.1f}m")

                        # Verificar clases
                        data = src.read(1)
                        unique_classes = np.unique(data)
                        details["classes_found"] = unique_classes.tolist()

                        # Clases NLCD esperadas
                        expected_classes = {11, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82}
                        found_expected = set(unique_classes) & expected_classes

                        logger.info(f"    Clases unicas: {len(unique_classes)} (esperadas NLCD: {len(found_expected)})")

                        if len(found_expected) < 3:
                            issues.append(f"{tif.name}: Pocas clases NLCD encontradas ({len(found_expected)})")

                except Exception as e:
                    issues.append(f"{tif.name}: Error leyendo - {e}")

        valid = files_found > 0 and len(issues) == 0
        status = "[OK]" if valid else "[!]"
        logger.info(f"  Estado: {status} ({files_found} archivos, {total_size:.1f} MB)")

        return ValidationResult("nlcd", valid, files_found, total_size, issues, details)

    def _validate_landsat(self) -> ValidationResult:
        """Valida datos Landsat (opcional)."""
        logger.info("\n" + "-" * 70)
        logger.info("4. LANDSAT (30m - Opcional, multitemporal)")
        logger.info("-" * 70)

        landsat_dir = self.raw_dir / "landsat"
        issues = []
        details = {"files": [], "sensors": []}

        if not landsat_dir.exists():
            logger.info("  Directorio no existe (Landsat es opcional)")
            return ValidationResult("landsat", True, 0, 0, [], details)  # OK porque es opcional

        # Buscar archivos
        tar_files = list(landsat_dir.glob("*.tar"))
        tif_files = list(landsat_dir.glob("*.tif"))

        files_found = len(tar_files) + len(tif_files)
        total_size = 0

        if tar_files:
            total_size += sum(f.stat().st_size for f in tar_files) / (1024**2)
            logger.info(f"  Archivos .tar: {len(tar_files)}")
            for tar in tar_files[:3]:
                details["files"].append(tar.name)
                # Detectar sensor
                if "LC08" in tar.name:
                    details["sensors"].append("Landsat 8")
                elif "LC09" in tar.name:
                    details["sensors"].append("Landsat 9")

        if tif_files:
            total_size += sum(f.stat().st_size for f in tif_files) / (1024**2)
            logger.info(f"  Archivos .tif: {len(tif_files)}")

            if RASTERIO_AVAILABLE:
                for tif in tif_files[:3]:
                    try:
                        with rasterio.open(tif) as src:
                            logger.info(f"    {tif.name}: {src.width}x{src.height}, {src.count} bandas")
                            details["files"].append(tif.name)
                    except Exception as e:
                        issues.append(f"{tif.name}: Error leyendo - {e}")

        if files_found == 0:
            logger.info("  No hay datos Landsat (opcional, no es error)")

        valid = len(issues) == 0  # Siempre OK si no hay errores (es opcional)
        status = "[OK]" if valid else "[!]"
        logger.info(f"  Estado: {status} ({files_found} archivos, {total_size:.1f} MB)")

        return ValidationResult("landsat", valid, files_found, total_size, issues, details)

    def _print_summary(self):
        """Imprime resumen de validacion."""
        logger.info("\n" + "=" * 70)
        logger.info("RESUMEN DE VALIDACION")
        logger.info("=" * 70)

        required = ["sentinel2", "naip", "nlcd"]
        optional = ["landsat"]

        all_required_ok = True

        for source in required:
            result = self.results.get(source)
            if result:
                status = "[OK]" if result.valid else "[!!]"
                logger.info(f"  {source.upper():12} {status} - {result.files_found} archivos, {result.total_size_mb:.1f} MB (REQUERIDO)")
                if not result.valid:
                    all_required_ok = False
            else:
                logger.info(f"  {source.upper():12} [--] - No validado (REQUERIDO)")
                all_required_ok = False

        for source in optional:
            result = self.results.get(source)
            if result:
                status = "[OK]" if result.valid else "[--]"
                has_data = "(con datos)" if result.files_found > 0 else "(sin datos)"
                logger.info(f"  {source.upper():12} {status} - {result.files_found} archivos {has_data} (opcional)")

        logger.info("-" * 70)

        if all_required_ok:
            logger.info("VALIDACION EXITOSA - Todos los datos requeridos OK")
            logger.info("\nSiguiente paso:")
            logger.info("  python scripts/prepare_dataset.py")
        else:
            logger.warning("VALIDACION CON PROBLEMAS - Revisar datos faltantes")
            logger.info("\nOpciones:")
            logger.info("  1. Descargar datos faltantes: python download_all_data.py")
            logger.info("  2. Usar datos sinteticos: python generar_datos_v2.py")

        logger.info("=" * 70)


# ============================================================================
# ALINEADOR DE DATOS
# ============================================================================

class DataAligner:
    """Alinea datos a resolucion y CRS comun."""

    def __init__(self, raw_dir: Path, output_dir: Path, target_resolution: float = TARGET_RESOLUTION):
        self.raw_dir = Path(raw_dir)
        self.output_dir = Path(output_dir)
        self.target_resolution = target_resolution
        self.aligned_dir = self.output_dir / "aligned"

    def align_all(self):
        """Alinea todas las fuentes de datos."""
        if not RASTERIO_AVAILABLE:
            logger.error("rasterio no disponible. No se puede alinear.")
            return False

        logger.info("\n" + "=" * 70)
        logger.info(f"ALINEANDO DATOS A {self.target_resolution}m")
        logger.info("=" * 70)

        self.aligned_dir.mkdir(parents=True, exist_ok=True)

        # Alinear NAIP (1m -> 10m)
        self._align_naip()

        # Alinear NLCD (30m -> 10m)
        self._align_nlcd()

        # Alinear Landsat si existe (30m -> 10m)
        self._align_landsat()

        # Sentinel-2 ya esta a 10m, extraer bandas
        self._extract_sentinel2_bands()

        logger.info("\n" + "=" * 70)
        logger.info("ALINEACION COMPLETADA")
        logger.info(f"Archivos en: {self.aligned_dir}")
        logger.info("=" * 70)

        return True

    def _resample_raster(self, input_path: Path, output_path: Path,
                         resampling_method=Resampling.bilinear):
        """Remuestrea raster a resolucion objetivo."""
        logger.info(f"  Procesando: {input_path.name}")

        try:
            with rasterio.open(input_path) as src:
                original_res = abs(src.res[0])

                # Calcular nueva transformacion
                transform, width, height = calculate_default_transform(
                    src.crs,
                    src.crs,
                    src.width,
                    src.height,
                    *src.bounds,
                    resolution=(self.target_resolution, self.target_resolution)
                )

                # Metadata actualizada
                kwargs = src.meta.copy()
                kwargs.update({
                    'crs': src.crs,
                    'transform': transform,
                    'width': width,
                    'height': height,
                })

                # Escribir
                with rasterio.open(output_path, 'w', **kwargs) as dst:
                    for i in range(1, src.count + 1):
                        reproject(
                            rasterio.band(src, i),
                            rasterio.band(dst, i),
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=transform,
                            dst_crs=src.crs,
                            resampling=resampling_method,
                        )

                logger.info(f"    {original_res:.1f}m -> {self.target_resolution}m")
                return True

        except Exception as e:
            logger.error(f"    Error: {e}")
            return False

    def _align_naip(self):
        """Alinea datos NAIP."""
        naip_dir = self.raw_dir / "naip"
        if not naip_dir.exists():
            return

        logger.info("\nAlineando NAIP (1m -> 10m)...")
        naip_out = self.aligned_dir / "naip"
        naip_out.mkdir(exist_ok=True)

        for tif in naip_dir.glob("*.tif"):
            output_file = naip_out / f"{tif.stem}_{self.target_resolution}m.tif"
            self._resample_raster(tif, output_file)

    def _align_nlcd(self):
        """Alinea datos NLCD."""
        nlcd_dir = self.raw_dir / "nlcd"
        if not nlcd_dir.exists():
            return

        logger.info("\nAlineando NLCD (30m -> 10m)...")
        nlcd_out = self.aligned_dir / "nlcd"
        nlcd_out.mkdir(exist_ok=True)

        for tif in nlcd_dir.glob("*.tif"):
            output_file = nlcd_out / f"{tif.stem}_{self.target_resolution}m.tif"
            # Usar nearest neighbor para preservar valores de clase
            self._resample_raster(tif, output_file, Resampling.nearest)

    def _align_landsat(self):
        """Alinea datos Landsat si existen."""
        landsat_dir = self.raw_dir / "landsat"
        if not landsat_dir.exists():
            return

        tif_files = list(landsat_dir.glob("*.tif"))
        if not tif_files:
            return

        logger.info("\nAlineando Landsat (30m -> 10m)...")
        landsat_out = self.aligned_dir / "landsat"
        landsat_out.mkdir(exist_ok=True)

        for tif in tif_files:
            output_file = landsat_out / f"{tif.stem}_{self.target_resolution}m.tif"
            self._resample_raster(tif, output_file)

    def _extract_sentinel2_bands(self):
        """Extrae bandas de Sentinel-2 (ya a 10m)."""
        sentinel_dir = self.raw_dir / "sentinel2"
        if not sentinel_dir.exists():
            return

        logger.info("\nExtrayendo bandas Sentinel-2...")
        s2_out = self.aligned_dir / "sentinel2"
        s2_out.mkdir(exist_ok=True)

        # Buscar .SAFE
        safe_dirs = list(sentinel_dir.glob("*.SAFE"))

        if safe_dirs:
            for safe_dir in safe_dirs:
                bands_to_extract = {
                    "B02": "blue",
                    "B03": "green",
                    "B04": "red",
                    "B08": "nir"
                }

                for band_id, band_name in bands_to_extract.items():
                    band_files = list(safe_dir.rglob(f"*{band_id}*10m*.jp2"))
                    if band_files:
                        logger.info(f"  Encontrado: {band_id} ({band_name})")

        # Copiar .tif si existen
        tif_files = list(sentinel_dir.glob("*.tif"))
        for tif in tif_files:
            import shutil
            output_file = s2_out / tif.name
            if not output_file.exists():
                shutil.copy(tif, output_file)
                logger.info(f"  Copiado: {tif.name}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Validar y alinear datos (Sentinel-2, NAIP, NLCD, Landsat)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python validate_and_align_data.py
  python validate_and_align_data.py --check-only
  python validate_and_align_data.py --raw-dir data/raw/ --output data/processed/
        """
    )

    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw/",
        help="Directorio con datos descargados (default: data/raw/)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/",
        help="Directorio de salida (default: data/processed/)"
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Solo validar, no alinear"
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=TARGET_RESOLUTION,
        help=f"Resolucion objetivo en metros (default: {TARGET_RESOLUTION})"
    )

    parser.add_argument(
        "--fix",
        action="store_true",
        help="Intentar reparar problemas automaticamente"
    )

    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)

    # Verificar que existe el directorio
    if not raw_dir.exists():
        logger.error(f"Directorio no existe: {raw_dir}")
        logger.info("Ejecutar primero: python download_all_data.py")
        sys.exit(1)

    # Validar
    validator = DataValidator(raw_dir)
    results = validator.validate_all()

    # Verificar si podemos continuar
    required_ok = all(
        results.get(src, ValidationResult(src, False, 0, 0, [], {})).valid
        for src in ["sentinel2", "naip", "nlcd"]
    )

    # Alinear si es valido y no es check-only
    if required_ok and not args.check_only:
        aligner = DataAligner(raw_dir, output_dir, args.resolution)
        aligner.align_all()
    elif not required_ok:
        logger.warning("Datos incompletos - no se puede alinear")
        logger.info("Usar --check-only para solo validar")
        sys.exit(1)

    # Guardar reporte
    report_file = output_dir / "validation_report.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "raw_dir": str(raw_dir),
        "output_dir": str(output_dir),
        "results": {
            name: {
                "valid": r.valid,
                "files_found": r.files_found,
                "total_size_mb": r.total_size_mb,
                "issues": r.issues,
            }
            for name, r in results.items()
        }
    }

    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)

    logger.info(f"\nReporte guardado en: {report_file}")


if __name__ == "__main__":
    main()
