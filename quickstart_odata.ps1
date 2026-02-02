# Quick Start - Descargar Sentinel-2 y Entrenar HACK (Windows PowerShell)
# ========================================================================

Write-Host "`n╔════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║  HACK Spectral Unmixing - Descarga y Entrenamiento Rápido  ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════╝`n" -ForegroundColor Cyan

# ============================================================================
# PASO 1: Verificar Dependencias
# ============================================================================

Write-Host "[1/4] Verificando dependencias..." -ForegroundColor Yellow
python test_odata_client.py

# ============================================================================
# PASO 2: Solicitar Credenciales
# ============================================================================

Write-Host "`n[2/4] Configurando credenciales Copernicus..." -ForegroundColor Yellow
Write-Host ""
Write-Host "¿Ya tienes cuenta en https://dataspace.copernicus.eu/?" -ForegroundColor White
Write-Host "  (Si no, crear una ahora - es gratis)" -ForegroundColor Gray
Write-Host ""

$email = Read-Host "Email"
$password = Read-Host "Contraseña" -AsSecureString
$plainPassword = [System.Net.NetworkCredential]::new("", $password).Password

$env:COPERNICUS_USERNAME = $email
$env:COPERNICUS_PASSWORD = $plainPassword

# ============================================================================
# PASO 3: Descargar Sentinel-2
# ============================================================================

Write-Host "`n[3/4] Descargando Sentinel-2 desde Copernicus..." -ForegroundColor Yellow

$region = "california"
$cloudCover = "20"
$maxResults = "3"
$outputDir = "data/raw/sentinel2"

Write-Host "  Región: $region" -ForegroundColor Green
Write-Host "  Cobertura nubosa máx: ${cloudCover}%" -ForegroundColor Green
Write-Host "  Máximo resultados: $maxResults" -ForegroundColor Green
Write-Host ""

python scripts/download_sentinel2_odata.py `
    --region $region `
    --cloud-cover $cloudCover `
    --max-results $maxResults `
    --output $outputDir

# ============================================================================
# PASO 4: Entrenar Modelo con Datos Sintéticos (test rápido)
# ============================================================================

Write-Host "`n[4/4] Entrenando modelo HACK con datos sintéticos..." -ForegroundColor Yellow
Write-Host "  (Datos reales requieren NLCD, que no está disponible en test)" -ForegroundColor Gray
Write-Host ""

python scripts/train.py `
    --synthetic `
    --epochs 10 `
    --batch-size 32

# ============================================================================
# Resumen
# ============================================================================

Write-Host "`n" -ForegroundColor Green
Write-Host "✓ ¡Entrenamiento completado!" -ForegroundColor Green
Write-Host ""
Write-Host "Siguientes pasos:" -ForegroundColor Yellow
Write-Host "  1. Descargar NLCD desde: https://www.mrlc.gov/data" -ForegroundColor White
Write-Host "  2. Preparar dataset con: python scripts/prepare_dataset.py" -ForegroundColor White
Write-Host "  3. Entrenar modelo real: python scripts/train.py --config configs/config.yaml" -ForegroundColor White
Write-Host "  4. Evaluar: python scripts/evaluate.py" -ForegroundColor White
Write-Host ""
Write-Host "Documentación:" -ForegroundColor Yellow
Write-Host "  - COPERNICUS_ODATA_GUIDE.md (guía completa)" -ForegroundColor White
Write-Host "  - IMPLEMENTATION_SUMMARY.md (qué fue implementado)" -ForegroundColor White
Write-Host "  - README.md (visión general)" -ForegroundColor White
