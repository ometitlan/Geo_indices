#!/bin/bash
# Quick Start - Descargar Sentinel-2 y Entrenar HACK
# ===================================================

set -e  # Exit on error

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  HACK Spectral Unmixing - Descarga y Entrenamiento Rápido  ║"
echo "╚════════════════════════════════════════════════════════════╝"

# ============================================================================
# PASO 1: Verificar Dependencias
# ============================================================================

echo -e "\n[1/4] Verificando dependencias..."
python test_odata_client.py

# ============================================================================
# PASO 2: Solicitar Credenciales
# ============================================================================

echo -e "\n[2/4] Configurando credenciales Copernicus..."
echo ""
echo "¿Ya tienes cuenta en https://dataspace.copernicus.eu/?"
echo "  (Si no, crear una ahora - es gratis)"
echo ""
read -p "Email: " EMAIL
read -sp "Contraseña: " PASSWORD
echo ""

export COPERNICUS_USERNAME="$EMAIL"
export COPERNICUS_PASSWORD="$PASSWORD"

# ============================================================================
# PASO 3: Descargar Sentinel-2
# ============================================================================

echo -e "\n[3/4] Descargando Sentinel-2 desde Copernicus..."

REGION="california"
CLOUD_COVER="20"
MAX_RESULTS="3"
OUTPUT_DIR="data/raw/sentinel2"

echo "  Región: $REGION"
echo "  Cobertura nubosa máx: ${CLOUD_COVER}%"
echo "  Máximo resultados: $MAX_RESULTS"
echo ""

python scripts/download_sentinel2_odata.py \
    --region "$REGION" \
    --cloud-cover "$CLOUD_COVER" \
    --max-results "$MAX_RESULTS" \
    --output "$OUTPUT_DIR"

# ============================================================================
# PASO 4: Entrenar Modelo con Datos Sintéticos (test rápido)
# ============================================================================

echo -e "\n[4/4] Entrenando modelo HACK con datos sintéticos..."
echo "  (Datos reales requieren NLCD, que no está disponible en test)"

python scripts/train.py \
    --synthetic \
    --epochs 10 \
    --batch-size 32

echo -e "\n✓ ¡Entrenamiento completado!"
echo ""
echo "Siguientes pasos:"
echo "  1. Descargar NLCD desde: https://www.mrlc.gov/data"
echo "  2. Preparar dataset con: python scripts/prepare_dataset.py"
echo "  3. Entrenar modelo real: python scripts/train.py --config configs/config.yaml"
echo "  4. Evaluar: python scripts/evaluate.py"
echo ""
echo "Documentación:"
echo "  - COPERNICUS_ODATA_GUIDE.md (guía completa)"
echo "  - IMPLEMENTATION_SUMMARY.md (qué fue implementado)"
echo "  - README.md (visión general)"
