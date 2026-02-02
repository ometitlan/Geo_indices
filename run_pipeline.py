#!/usr/bin/env python3
"""
RUN_PIPELINE.PY - Ejecutar pipeline completo HACK Spectral Unmixing
===================================================================

Ejecuta automáticamente:
1. Validación y alineación de datos
2. Preparación de dataset
3. Entrenamiento
4. Evaluación

Uso:
    python run_pipeline.py                    # Pipeline completo
    python run_pipeline.py --validate-only    # Solo validación
    python run_pipeline.py --prepare-only     # Solo preparación
    python run_pipeline.py --train-only       # Solo entrenamiento
"""

import subprocess
import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent

STEPS = {
    'validate': {
        'script': 'scripts/validate_and_align_data.py',
        'description': 'Validación y alineación de datos',
    },
    'prepare': {
        'script': 'scripts/prepare_dataset.py',
        'description': 'Preparación de dataset (bags)',
    },
    'train': {
        'script': 'scripts/train.py',
        'description': 'Entrenamiento del modelo',
    },
    'evaluate': {
        'script': 'scripts/evaluate.py',
        'description': 'Evaluación del modelo',
    },
}

def run_step(step_name, step_config):
    """Ejecutar un paso del pipeline."""
    logger.info(f"\n{'='*70}")
    logger.info(f"[{step_name.upper()}] {step_config['description']}")
    logger.info('='*70)
    
    script_path = PROJECT_ROOT / step_config['script']
    
    if not script_path.exists():
        logger.error(f"✗ Archivo no encontrado: {script_path}")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            check=True
        )
        
        logger.info(f"✓ {step_name} completado exitosamente")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ Error en {step_name}: {e}")
        return False
    except KeyboardInterrupt:
        logger.warning(f"⊗ {step_name} interrumpido por usuario")
        return False
    except Exception as e:
        logger.error(f"✗ Error inesperado en {step_name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Ejecutar HACK Spectral Unmixing pipeline')
    parser.add_argument('--validate-only', action='store_true', help='Solo validación')
    parser.add_argument('--prepare-only', action='store_true', help='Solo preparación')
    parser.add_argument('--train-only', action='store_true', help='Solo entrenamiento')
    parser.add_argument('--evaluate-only', action='store_true', help='Solo evaluación')
    
    args = parser.parse_args()
    
    # Determinar qué pasos ejecutar
    if args.validate_only:
        steps_to_run = ['validate']
    elif args.prepare_only:
        steps_to_run = ['prepare']
    elif args.train_only:
        steps_to_run = ['train']
    elif args.evaluate_only:
        steps_to_run = ['evaluate']
    else:
        # Pipeline completo
        steps_to_run = ['validate', 'prepare', 'train', 'evaluate']
    
    logger.info("\n")
    logger.info("╔" + "="*68 + "╗")
    logger.info("║ " + " "*10 + "HACK SPECTRAL UNMIXING - PIPELINE" + " "*24 + " ║")
    logger.info("╚" + "="*68 + "╝")
    logger.info(f"\nEjecutando {len(steps_to_run)} paso(s):")
    for step in steps_to_run:
        logger.info(f"  • {STEPS[step]['description']}")
    
    # Ejecutar pasos
    results = {}
    for step in steps_to_run:
        success = run_step(step, STEPS[step])
        results[step] = success
        
        if not success:
            logger.warning(f"\n⊗ Pipeline detenido en paso: {step}")
            break
    
    # Resumen final
    logger.info(f"\n{'='*70}")
    logger.info("RESUMEN DE EJECUCIÓN")
    logger.info('='*70)
    
    for step in steps_to_run:
        status = '✓' if results.get(step, False) else '✗'
        desc = STEPS[step]['description']
        logger.info(f"{status} {step:12} - {desc}")
    
    completed = sum(1 for v in results.values() if v)
    total = len(steps_to_run)
    
    logger.info(f"\nTotal: {completed}/{total} pasos completados")
    
    if completed == total:
        logger.info("\n✓ ¡PIPELINE COMPLETADO EXITOSAMENTE!")
        return 0
    else:
        logger.error("\n✗ Pipeline terminó con errores")
        return 1


if __name__ == "__main__":
    sys.exit(main())
