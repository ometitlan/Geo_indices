#!/usr/bin/env python3
"""
CHECK_INTEGRATION.PY - VERIFICADOR DE INTEGRIDAD DEL SISTEMA
=============================================================

Verifica que todas las bases de datos y scripts estén correctamente
integrados y listos para usar.

Uso:
    python check_integration.py

Verifica:
    ✅ Archivos de configuración (configs/)
    ✅ Scripts de descarga (scripts/)
    ✅ Scripts de procesamiento (scripts/)
    ✅ Modelos (models/)
    ✅ Utilitarios (utils/)
    ✅ Dependencias de Python
    ✅ Datos descargados (data/)
    ✅ Estructura de directorios

Salida:
    - REPORTE de integridad con estado detallado
    - LISTA de acciones necesarias
    - INSTRUCCIONES para próximos pasos
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import importlib.util

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"

# Archivos requeridos
REQUIRED_FILES = {
    "Configuración": {
        "configs/config.yaml": "Configuración del modelo",
        "configs/__init__.py": "Init configs",
    },
    "Scripts de descarga": {
        "scripts/download_sentinel2_odata.py": "Descarga Sentinel-2",
        "scripts/download_usgs_data.py": "Descarga NAIP/NLCD",
        "setup_databases.py": "Maestro de descargas",
    },
    "Scripts de procesamiento": {
        "scripts/validate_and_align_data.py": "Validación y alineamiento",
        "scripts/prepare_dataset.py": "Preparación de bags",
        "scripts/train.py": "Entrenamiento",
        "scripts/evaluate.py": "Evaluación",
    },
    "Modelos": {
        "models/deepset.py": "Arquitectura DeepSet",
    },
    "Utilidades": {
        "utils/dataset.py": "DataLoaders PyTorch",
        "utils/metrics.py": "Métricas de evaluación",
        "utils/visualization.py": "Visualizaciones",
    },
    "Tests": {
        "tests/test_model.py": "Tests del modelo",
    },
}

# Librerías Python requeridas
REQUIRED_PACKAGES = {
    "torch": "PyTorch (deep learning)",
    "torchvision": "TorchVision (CV utilities)",
    "numpy": "NumPy (arrays)",
    "rasterio": "Rasterio (GIS rasters)",
    "shapely": "Shapely (geometría)",
    "requests": "Requests (HTTP)",
    "yaml": "PyYAML (config files)",
    "PIL": "Pillow (imágenes)",
}

# Directorios esperados
EXPECTED_DIRECTORIES = {
    "data/raw/": "Raw data (descargas)",
    "data/raw/nlcd/": "NLCD 2021 data (etiquetas)",
    "data/raw/naip/": "NAIP imagery (1m)",
    "data/raw/sentinel2/": "Sentinel-2 data (10m)",
    "data/raw/landsat/": "Landsat data (30m, opcional)",
    "data/processed/": "Processed data",
    "data/processed/aligned/": "Aligned rasters",
    "checkpoints/": "Model checkpoints",
    "notebooks/": "Jupyter notebooks",
}


# ============================================================================
# VERIFICADORES
# ============================================================================

class FileChecker:
    """Verifica existencia y estado de archivos."""
    
    @staticmethod
    def check_files() -> Dict[str, Dict]:
        """Verificar archivos requeridos."""
        results = {}
        
        for category, files in REQUIRED_FILES.items():
            results[category] = {}
            for file_path, description in files.items():
                full_path = PROJECT_ROOT / file_path
                exists = full_path.exists()
                size_kb = full_path.stat().st_size / 1024 if exists else 0
                
                results[category][file_path] = {
                    'exists': exists,
                    'description': description,
                    'size_kb': size_kb,
                    'status': '✅' if exists else '❌'
                }
        
        return results


class DependencyChecker:
    """Verifica dependencias de Python."""
    
    @staticmethod
    def check_packages() -> Dict[str, Dict]:
        """Verificar paquetes instalados."""
        results = {}
        
        for package, description in REQUIRED_PACKAGES.items():
            try:
                spec = importlib.util.find_spec(package)
                installed = spec is not None
                version = "instalado"
                
                # Intentar obtener versión
                if installed:
                    try:
                        mod = __import__(package)
                        version = getattr(mod, '__version__', 'desconocida')
                    except:
                        pass
                
                results[package] = {
                    'installed': installed,
                    'version': version,
                    'description': description,
                    'status': '✅' if installed else '❌'
                }
            except:
                results[package] = {
                    'installed': False,
                    'version': 'N/A',
                    'description': description,
                    'status': '❌'
                }
        
        return results


class DirectoryChecker:
    """Verifica estructura de directorios."""
    
    @staticmethod
    def check_directories() -> Dict[str, Dict]:
        """Verificar directorios."""
        results = {}
        
        for dir_path, description in EXPECTED_DIRECTORIES.items():
            full_path = PROJECT_ROOT / dir_path
            exists = full_path.exists()
            
            if exists:
                try:
                    file_count = len(list(full_path.glob('*')))
                    size_mb = sum(f.stat().st_size for f in full_path.rglob('*') 
                                 if f.is_file()) / (1024**2)
                except:
                    file_count = 0
                    size_mb = 0
            else:
                file_count = 0
                size_mb = 0
            
            results[dir_path] = {
                'exists': exists,
                'file_count': file_count,
                'size_mb': size_mb,
                'description': description,
                'status': '✅' if exists else '⚠️'
            }
        
        return results


class DataChecker:
    """Verifica estado de datos descargados."""
    
    @staticmethod
    def check_data() -> Dict[str, Dict]:
        """Verificar datos descargados."""
        results = {}
        
        # NLCD
        nlcd_dir = DATA_DIR / "raw/nlcd"
        nlcd_files = list(nlcd_dir.glob("*.tif")) if nlcd_dir.exists() else []
        results['NLCD'] = {
            'downloaded': len(nlcd_files) > 0,
            'file_count': len(nlcd_files),
            'size_mb': sum(f.stat().st_size for f in nlcd_files) / (1024**2) if nlcd_files else 0,
            'status': '✅' if nlcd_files else '❌'
        }
        
        # NAIP
        naip_dir = DATA_DIR / "raw/naip"
        naip_files = list(naip_dir.glob("*.tif")) if naip_dir.exists() else []
        results['NAIP'] = {
            'downloaded': len(naip_files) > 0,
            'file_count': len(naip_files),
            'size_mb': sum(f.stat().st_size for f in naip_files) / (1024**2) if naip_files else 0,
            'status': '✅' if naip_files else '❌'
        }
        
        # Sentinel-2
        s2_dir = DATA_DIR / "raw/sentinel2"
        # Aceptar .SAFE (formato estándar descargado) o .tif (processed)
        s2_files = list(s2_dir.glob("*.SAFE")) if s2_dir.exists() else []
        s2_tif_files = list(s2_dir.glob("*.tif")) if s2_dir.exists() else []
        all_s2_files = s2_files + s2_tif_files
        
        s2_size = 0
        if s2_files:
            s2_size = sum(sum(f.stat().st_size for f in safe.rglob('*') if f.is_file()) 
                          for safe in s2_files) / (1024**2)
        if s2_tif_files:
            s2_size += sum(f.stat().st_size for f in s2_tif_files) / (1024**2)
        
        results['Sentinel-2'] = {
            'downloaded': len(all_s2_files) > 0,
            'file_count': len(all_s2_files),
            'size_mb': s2_size,
            'status': '✅' if all_s2_files else '❌'
        }

        # Landsat (opcional)
        landsat_dir = DATA_DIR / "raw/landsat"
        landsat_files = []
        if landsat_dir.exists():
            landsat_files = list(landsat_dir.glob("*.tif")) + list(landsat_dir.glob("*.tar"))

        results['Landsat'] = {
            'downloaded': len(landsat_files) > 0,
            'file_count': len(landsat_files),
            'size_mb': sum(f.stat().st_size for f in landsat_files) / (1024**2) if landsat_files else 0,
            'status': '✅' if landsat_files else '⚪',  # Circulo blanco = opcional
            'optional': True
        }

        return results


# ============================================================================
# REPORTES
# ============================================================================

def print_header(title: str, char: str = "="):
    """Imprimir encabezado formateado."""
    logger.info("")
    logger.info(char * 70)
    logger.info(f"  {title}")
    logger.info(char * 70)


def report_files():
    """Reporte de archivos."""
    print_header("📁 VERIFICACIÓN DE ARCHIVOS")
    
    results = FileChecker.check_files()
    total_files = 0
    found_files = 0
    
    for category, files in results.items():
        logger.info(f"\n{category}:")
        for file_path, info in files.items():
            total_files += 1
            if info['exists']:
                found_files += 1
                size_str = f"({info['size_kb']:.1f} KB)" if info['size_kb'] > 0 else ""
                logger.info(f"  {info['status']} {file_path:40} {size_str}")
            else:
                logger.info(f"  {info['status']} {file_path:40} FALTANTE")
    
    logger.info(f"\nTotal: {found_files}/{total_files} archivos encontrados")
    return found_files == total_files


def report_dependencies():
    """Reporte de dependencias."""
    print_header("📦 VERIFICACIÓN DE DEPENDENCIAS PYTHON")
    
    results = DependencyChecker.check_packages()
    total = len(results)
    installed = sum(1 for r in results.values() if r['installed'])
    
    for package, info in results.items():
        version_str = f"v{info['version']}" if info['installed'] else "NO INSTALADO"
        logger.info(f"  {info['status']} {package:15} {version_str:20} ({info['description']})")
    
    logger.info(f"\nTotal: {installed}/{total} paquetes instalados")
    return installed == total


def report_directories():
    """Reporte de directorios."""
    print_header("📂 VERIFICACIÓN DE DIRECTORIOS")
    
    results = DirectoryChecker.check_directories()
    total = len(results)
    exists = sum(1 for r in results.values() if r['exists'])
    
    for dir_path, info in results.items():
        if info['exists']:
            size_str = f"{info['size_mb']:.1f} MB" if info['size_mb'] > 0 else "vacío"
            logger.info(f"  {info['status']} {dir_path:30} ({size_str})")
        else:
            logger.info(f"  {info['status']} {dir_path:30} NO EXISTE (se creará si es necesario)")
    
    logger.info(f"\nTotal: {exists}/{total} directorios existen")
    return exists == total


def report_data():
    """Reporte de datos descargados."""
    print_header("💾 ESTADO DE BASES DE DATOS")

    results = DataChecker.check_data()
    required_sources = ['NLCD', 'NAIP', 'Sentinel-2']
    optional_sources = ['Landsat']

    required_downloaded = sum(1 for name in required_sources
                              if results.get(name, {}).get('downloaded', False))

    logger.info("\nFuentes REQUERIDAS:")
    for db_name in required_sources:
        info = results.get(db_name, {'downloaded': False, 'status': '❌', 'file_count': 0, 'size_mb': 0})
        if info['downloaded']:
            logger.info(f"  {info['status']} {db_name:15} {info['file_count']} archivo(s) ({info['size_mb']:.1f} MB)")
        else:
            logger.info(f"  {info['status']} {db_name:15} PENDIENTE")

    logger.info("\nFuentes OPCIONALES:")
    for db_name in optional_sources:
        info = results.get(db_name, {'downloaded': False, 'status': '⚪', 'file_count': 0, 'size_mb': 0})
        if info['downloaded']:
            logger.info(f"  {info['status']} {db_name:15} {info['file_count']} archivo(s) ({info['size_mb']:.1f} MB)")
        else:
            logger.info(f"  {info['status']} {db_name:15} No descargado (opcional)")

    logger.info(f"\nRequeridas: {required_downloaded}/{len(required_sources)}")
    return required_downloaded == len(required_sources)


# ============================================================================
# RESUMEN Y ACCIONES
# ============================================================================

def show_summary():
    """Mostrar resumen de integridad."""
    print_header("📊 RESUMEN DE INTEGRIDAD DEL SISTEMA")
    
    files_ok = sum(1 for cat in FileChecker.check_files().values() 
                   for f in cat.values() if f['exists'])
    total_files = sum(len(cat) for cat in FileChecker.check_files().values())
    
    deps_ok = sum(1 for r in DependencyChecker.check_packages().values() if r['installed'])
    total_deps = len(DependencyChecker.check_packages())
    
    dirs_ok = sum(1 for r in DirectoryChecker.check_directories().values() if r['exists'])
    total_dirs = len(DirectoryChecker.check_directories())
    
    data_ok = sum(1 for r in DataChecker.check_data().values() if r['downloaded'])
    total_data = len(DataChecker.check_data())
    
    logger.info(f"Archivos:      {files_ok}/{total_files} ✅" if files_ok == total_files 
               else f"Archivos:      {files_ok}/{total_files} ⚠️")
    logger.info(f"Dependencias:  {deps_ok}/{total_deps} ✅" if deps_ok == total_deps 
               else f"Dependencias:  {deps_ok}/{total_deps} ⚠️")
    logger.info(f"Directorios:   {dirs_ok}/{total_dirs} ✅" if dirs_ok == total_dirs 
               else f"Directorios:   {dirs_ok}/{total_dirs} ⚠️")
    logger.info(f"Bases de datos: {data_ok}/{total_data} ✅" if data_ok > 0 
               else f"Bases de datos: {data_ok}/{total_data} ❌")
    
    all_ok = (files_ok == total_files and deps_ok == total_deps and 
              dirs_ok == total_dirs and data_ok > 0)
    
    return all_ok


def show_next_steps():
    """Mostrar próximos pasos."""
    print_header("🚀 PRÓXIMOS PASOS", "=")
    
    data_ok = sum(1 for r in DataChecker.check_data().values() if r['downloaded'])
    
    if data_ok == 0:
        logger.info("\n1. DESCARGAR BASES DE DATOS")
        logger.info("   Ejecutar: python setup_databases.py setup-wizard")
        logger.info("   O individual:")
        logger.info("   - NLCD: python setup_databases.py nlcd")
        logger.info("   - NAIP: python setup_databases.py naip --region california")
        logger.info("   - Sentinel-2: python setup_databases.py sentinel2")
        logger.info("\n2. VALIDAR Y ALINEAR")
        logger.info("   python scripts/validate_and_align_data.py")
        logger.info("\n3. PREPARAR DATASET")
        logger.info("   python scripts/prepare_dataset.py")
        logger.info("\n4. ENTRENAR MODELO")
        logger.info("   python scripts/train.py --config configs/config.yaml")
        logger.info("\n5. EVALUAR RESULTADOS")
        logger.info("   python scripts/evaluate.py")
    
    elif data_ok < 3:
        logger.info(f"\n✅ {data_ok}/3 bases de datos descargadas")
        logger.info("\n1. COMPLETAR DESCARGAS")
        logger.info("   python setup_databases.py status")
        missing = 3 - data_ok
        logger.info(f"   (Faltan {missing} base(s))")
        logger.info("\n2. Una vez completado:")
        logger.info("   python scripts/validate_and_align_data.py")
        logger.info("   python scripts/prepare_dataset.py")
        logger.info("   python scripts/train.py")
    
    else:
        logger.info("\n✅ TODAS LAS BASES DE DATOS DESCARGADAS")
        logger.info("\n1. VALIDAR Y ALINEAR")
        logger.info("   python scripts/validate_and_align_data.py")
        logger.info("\n2. PREPARAR DATASET")
        logger.info("   python scripts/prepare_dataset.py")
        logger.info("\n3. ENTRENAR MODELO")
        logger.info("   python scripts/train.py --config configs/config.yaml")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Función principal."""
    logger.info("\n")
    logger.info("╔" + "=" * 68 + "╗")
    logger.info("║" + " " * 15 + "VERIFICADOR DE INTEGRIDAD DEL SISTEMA" + " " * 15 + "║")
    logger.info("║" + " " * 18 + "HACK Spectral Unmixing" + " " * 28 + "║")
    logger.info("╚" + "=" * 68 + "╝")
    
    # Ejecutar verificaciones
    report_files()
    report_dependencies()
    report_directories()
    report_data()
    
    # Resumen
    all_ok = show_summary()
    
    # Próximos pasos
    show_next_steps()
    
    print_header("", "=")
    
    if all_ok:
        logger.info("\n✅ SISTEMA COMPLETAMENTE FUNCIONAL")
        logger.info("   Puedes proceder con las descargas.")
    else:
        logger.info("\n⚠️  ALGUNAS VERIFICACIONES TIENEN ADVERTENCIAS")
        logger.info("   Revisa los reportes arriba y ejecuta las acciones necesarias.")
    
    logger.info("")


if __name__ == "__main__":
    main()
