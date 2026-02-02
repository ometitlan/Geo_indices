#!/usr/bin/env python3
"""
Generador de Excel: Especificaciones de Imágenes Satelitales
=============================================================

Crea un archivo Excel detallado con las características de cada
fuente de datos del sistema HACK (actualizado con datos reales).

Uso:
    python create_image_specs_excel.py
"""

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path
import rasterio
import numpy as np
from datetime import datetime


def get_dataset_stats():
    """Obtiene estadísticas reales del dataset"""
    PROJECT_ROOT = Path(__file__).parent
    DATA_DIR = PROJECT_ROOT / "data" / "raw"
    
    stats = {}
    
    for data_type in ['nlcd', 'sentinel2', 'naip']:
        type_dir = DATA_DIR / data_type
        files = sorted(type_dir.glob("*.tif"))
        
        if not files:
            continue
        
        total_size = 0
        widths = []
        heights = []
        bands = []
        
        for filepath in files:
            total_size += filepath.stat().st_size / (1024 * 1024)
            with rasterio.open(filepath) as src:
                widths.append(src.width)
                heights.append(src.height)
                bands.append(src.count)
        
        stats[data_type] = {
            'count': len(files),
            'total_size': total_size,
            'avg_width': int(np.mean(widths)),
            'avg_height': int(np.mean(heights)),
            'bands': bands[0] if bands else 0
        }
    
    return stats


def create_excel():
    """Crea un archivo Excel con especificaciones de imágenes."""
    
    # Obtener estadísticas reales del dataset
    stats = get_dataset_stats()
    
    # Crear workbook
    wb = openpyxl.Workbook()
    
    # ========================================================================
    # Hoja 1: Resumen General
    # ========================================================================
    ws1 = wb.active
    ws1.title = "Resumen General"
    
    # Estilos
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=12)
    subheader_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    subheader_font = Font(bold=True, color="1F4E78", size=11)
    border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    
    # Título
    ws1['A1'] = "SISTEMA HACK - Especificaciones de Imágenes Satelitales"
    ws1['A1'].font = Font(bold=True, size=14, color="FFFFFF")
    ws1['A1'].fill = header_fill
    ws1.merge_cells('A1:E1')
    ws1['A1'].alignment = Alignment(horizontal='center', vertical='center')
    ws1.row_dimensions[1].height = 25
    
    # Datos de resumen
    row = 3
    
    headers = ["Fuente de Datos", "Resolución", "Cobertura", "Bandas", "Tamaño Típico"]
    for col, header in enumerate(headers, 1):
        cell = ws1.cell(row=row, column=col)
        cell.value = header
        cell.fill = subheader_fill
        cell.font = subheader_font
        cell.border = border
        cell.alignment = Alignment(horizontal='center', vertical='center')
    
    ws1.row_dimensions[row].height = 20
    
    # Datos
    data = [
        ["Sentinel-2 L2A", "10m", f"Global ({stats.get('sentinel2', {}).get('count', '?')} escenas)", "11 bandas multiespectrales", f"{stats.get('sentinel2', {}).get('total_size', 0):.1f} MB"],
        ["NAIP", "1m", f"California ({stats.get('naip', {}).get('count', '?')} escenas)", "4 bandas (RGBI)", f"{stats.get('naip', {}).get('total_size', 0):.1f} MB"],
        ["NLCD 2021", "30m", f"California ({stats.get('nlcd', {}).get('count', '?')} escenas)", "1 banda (clasificación)", f"{stats.get('nlcd', {}).get('total_size', 0):.1f} MB"],
        ["Bags (Procesados)", "32×32 píx", f"~{stats.get('naip', {}).get('count', 0) * 10} bags estimados", "4 canales (RGBI)", "~512 KB/bag"]
    ]
    
    for row_data in data:
        row += 1
        for col, value in enumerate(row_data, 1):
            cell = ws1.cell(row=row, column=col)
            cell.value = value
            cell.border = border
            cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
    
    # Ajustar columnas
    ws1.column_dimensions['A'].width = 25
    ws1.column_dimensions['B'].width = 15
    ws1.column_dimensions['C'].width = 20
    ws1.column_dimensions['D'].width = 25
    ws1.column_dimensions['E'].width = 20
    
    # ========================================================================
    # Hoja 2: Sentinel-2 Detallado
    # ========================================================================
    ws2 = wb.create_sheet("Sentinel-2")
    
    ws2['A1'] = "SENTINEL-2 L2A - Especificaciones Detalladas"
    ws2['A1'].font = Font(bold=True, size=14, color="FFFFFF")
    ws2['A1'].fill = header_fill
    ws2.merge_cells('A1:G1')
    ws2['A1'].alignment = Alignment(horizontal='center', vertical='center')
    ws2.row_dimensions[1].height = 25
    
    row = 3
    headers = ["Banda", "Nombre", "Longitud Onda", "Resolución", "Uso Principal", "Rango de Valores", "En HACK"]
    for col, header in enumerate(headers, 1):
        cell = ws2.cell(row=row, column=col)
        cell.value = header
        cell.fill = subheader_fill
        cell.font = subheader_font
        cell.border = border
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws2.row_dimensions[row].height = 25
    
    bands_data = [
        ["B1", "Coastal aerosol", "443 nm", "60m", "Detección de aerosoles costeros", "0-10000", "❌ No usado"],
        ["B2", "Azul", "490 nm", "10m", "RGB, penetración agua", "0-10000", "✅ Sí (RGB)"],
        ["B3", "Verde", "560 nm", "10m", "RGB, vegetación", "0-10000", "✅ Sí (RGB)"],
        ["B4", "Rojo", "665 nm", "10m", "RGB, vegetación", "0-10000", "✅ Sí (RGB)"],
        ["B5", "Red Edge", "705 nm", "20m", "Borde rojo, vegetación", "0-10000", "❌ No usado"],
        ["B6", "Red Edge", "740 nm", "20m", "Borde rojo, vegetación", "0-10000", "❌ No usado"],
        ["B7", "Red Edge", "783 nm", "20m", "Borde rojo, vegetación", "0-10000", "❌ No usado"],
        ["B8", "NIR", "842 nm", "10m", "⭐ Vegetación (crítica)", "0-10000", "✅ Sí (NIR)"],
        ["B8A", "Red Edge", "865 nm", "20m", "Borde rojo NIR", "0-10000", "❌ No usado"],
        ["B11", "SWIR 1", "1610 nm", "20m", "Suelo, agua, incendios", "0-10000", "❌ No usado"],
        ["B12", "SWIR 2", "2190 nm", "20m", "Suelo, agua", "0-10000", "❌ No usado"],
    ]
    
    for band_data in bands_data:
        row += 1
        for col, value in enumerate(band_data, 1):
            cell = ws2.cell(row=row, column=col)
            cell.value = value
            cell.border = border
            cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
            if "✅" in str(value):
                cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
            elif "❌" in str(value):
                cell.fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    
    # Ajustar columnas
    for col in range(1, 8):
        ws2.column_dimensions[get_column_letter(col)].width = 18
    
    # ========================================================================
    # Hoja 3: NAIP
    # ========================================================================
    ws3 = wb.create_sheet("NAIP")
    
    ws3['A1'] = "NAIP (National Agriculture Imagery Program)"
    ws3['A1'].font = Font(bold=True, size=14, color="FFFFFF")
    ws3['A1'].fill = header_fill
    ws3.merge_cells('A1:F1')
    ws3['A1'].alignment = Alignment(horizontal='center', vertical='center')
    ws3.row_dimensions[1].height = 25
    
    row = 3
    
    specs = [
        ("Resolución", "1 metro × 1 metro"),
        ("Cobertura", "Continental United States (CONUS)"),
        ("Bandas", "4 - RGBI (Red, Green, Blue, Infrared)"),
        ("Rango de Valores", "0-255 (8-bit)"),
        ("Tamaño típico por tile", "500-800 MB"),
        ("Fuente", "USGS Geological Survey"),
        ("Actualización", "1-2 años (según región)"),
        ("Formato", "GeoTIFF"),
        ("Datum", "WGS84 (EPSG:4326)"),
        ("", ""),
        ("Uso en HACK", "Proporciona detalles locales muy finos"),
        ("", "Extraer patches de 32×32 píxeles (32m reales)"),
        ("", "Combinar con NLCD para calcular proporciones"),
    ]
    
    for label, value in specs:
        row += 1
        cell_label = ws3.cell(row=row, column=1)
        cell_value = ws3.cell(row=row, column=2)
        
        cell_label.value = label
        cell_value.value = value
        
        if label:
            cell_label.font = Font(bold=True, color="1F4E78")
            cell_label.fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
        
        cell_label.border = border
        cell_value.border = border
        cell_label.alignment = Alignment(horizontal='left', vertical='center')
        cell_value.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
    
    ws3.column_dimensions['A'].width = 25
    ws3.column_dimensions['B'].width = 50
    
    # ========================================================================
    # Hoja 4: NLCD
    # ========================================================================
    ws4 = wb.create_sheet("NLCD")
    
    ws4['A1'] = "NLCD 2021 (National Land Cover Database)"
    ws4['A1'].font = Font(bold=True, size=14, color="FFFFFF")
    ws4['A1'].fill = header_fill
    ws4.merge_cells('A1:D1')
    ws4['A1'].alignment = Alignment(horizontal='center', vertical='center')
    ws4.row_dimensions[1].height = 25
    
    row = 3
    
    specs = [
        ("Resolución", "30 metros × 30 metros"),
        ("Cobertura", "Continental United States"),
        ("Año", "2021"),
        ("Bandas", "1 - Clasificación temática"),
        ("Número de clases", "16 categorías NLCD"),
        ("Rango de Valores", "0-255 (código de clase)"),
        ("Tamaño típico", "200-300 MB"),
        ("Fuente", "USGS & EPA"),
        ("Formato", "GeoTIFF"),
        ("Datum", "WGS84 (EPSG:4326)"),
        ("", ""),
        ("Uso en HACK", "Ground truth para calcular proporciones"),
        ("", "Mapeo a 4 clases principales"),
        ("", "Supervisión débil para entrenamiento"),
    ]
    
    for label, value in specs:
        row += 1
        cell_label = ws4.cell(row=row, column=1)
        cell_value = ws4.cell(row=row, column=2)
        
        cell_label.value = label
        cell_value.value = value
        
        if label:
            cell_label.font = Font(bold=True, color="1F4E78")
            cell_label.fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
        
        cell_label.border = border
        cell_value.border = border
        cell_label.alignment = Alignment(horizontal='left', vertical='center')
        cell_value.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
    
    # Agregar tabla de clases NLCD
    row += 3
    ws4.cell(row=row, column=1).value = "Mapeo de Clases NLCD → HACK"
    ws4.cell(row=row, column=1).font = Font(bold=True, size=12, color="1F4E78")
    
    row += 1
    headers = ["Código NLCD", "Nombre NLCD", "Clase HACK", "Color"]
    for col, header in enumerate(headers, 1):
        cell = ws4.cell(row=row, column=col)
        cell.value = header
        cell.fill = subheader_fill
        cell.font = subheader_font
        cell.border = border
    
    classes = [
        [41, "Deciduous Forest", "Vegetación", "🟢"],
        [42, "Evergreen Forest", "Vegetación", "🟢"],
        [43, "Mixed Forest", "Vegetación", "🟢"],
        [52, "Shrub/Scrub", "Vegetación", "🟢"],
        [71, "Grassland", "Vegetación", "🟢"],
        [81, "Pasture/Hay", "Vegetación", "🟢"],
        [82, "Cultivated Crops", "Vegetación", "🟢"],
        [31, "Barren Land", "Suelo", "🟡"],
        [11, "Open Water", "Agua", "🔵"],
        [21, "Dev. Open Space", "Urbano", "🔴"],
        [22, "Dev. Low Intensity", "Urbano", "🔴"],
        [23, "Dev. Med Intensity", "Urbano", "🔴"],
        [24, "Dev. High Intensity", "Urbano", "🔴"],
    ]
    
    for class_data in classes:
        row += 1
        for col, value in enumerate(class_data, 1):
            cell = ws4.cell(row=row, column=col)
            cell.value = value
            cell.border = border
            cell.alignment = Alignment(horizontal='center', vertical='center')
    
    for col in range(1, 5):
        ws4.column_dimensions[get_column_letter(col)].width = 20
    
    # ========================================================================
    # Hoja 5: Bags (Datos Procesados)
    # ========================================================================
    ws5 = wb.create_sheet("Bags (Procesados)")
    
    ws5['A1'] = "BAGS - Datos Procesados del Sistema HACK"
    ws5['A1'].font = Font(bold=True, size=14, color="FFFFFF")
    ws5['A1'].fill = header_fill
    ws5.merge_cells('A1:E1')
    ws5['A1'].alignment = Alignment(horizontal='center', vertical='center')
    ws5.row_dimensions[1].height = 25
    
    row = 3
    
    specs = [
        ("Estructura de archivos", "bag_XXXXXX.npz (archivo comprimido NumPy)"),
        ("Contenido", "Patches + Proporciones de clases"),
        ("Patches por bag", "16-64 patches"),
        ("Tamaño de patch", "32×32 píxeles (32m × 32m real)"),
        ("Canales", "4 (RGBI de NAIP)"),
        ("Proporciones", "Vector [vegetación, urbano, agua, suelo]"),
        ("Rango de proporciones", "0.0-1.0 (suma = 1.0)"),
        ("Tamaño típico por bag", "~512 KB"),
        ("", ""),
        ("Ejemplo bag", "bag_001234.npz"),
        ("├─ patches.shape", "(32, 4, 32, 32)"),
        ("│   32 patches × 4 bandas × 32×32 píxeles", ""),
        ("├─ proportions", "[0.50, 0.25, 0.20, 0.05]"),
        ("│   Vegetación, Urbano, Agua, Suelo", ""),
        ("└─ Tamaño en disco", "512 KB"),
    ]
    
    for label, value in specs:
        row += 1
        cell_label = ws5.cell(row=row, column=1)
        cell_value = ws5.cell(row=row, column=2)
        
        cell_label.value = label
        cell_value.value = value
        
        if label and "ejemplo" not in label.lower():
            cell_label.font = Font(bold=True, color="1F4E78")
            cell_label.fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
        elif "exemplo" in label.lower():
            cell_label.font = Font(bold=True, size=11, color="FFFFFF")
            cell_label.fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        
        cell_label.border = border
        cell_value.border = border
        cell_label.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
        cell_value.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
    
    ws5.column_dimensions['A'].width = 40
    ws5.column_dimensions['B'].width = 50
    
    # ========================================================================
    # Hoja 6: Comparativa
    # ========================================================================
    ws6 = wb.create_sheet("Comparativa")
    
    ws6['A1'] = "COMPARATIVA DE CARACTERÍSTICAS"
    ws6['A1'].font = Font(bold=True, size=14, color="FFFFFF")
    ws6['A1'].fill = header_fill
    ws6.merge_cells('A1:E1')
    ws6['A1'].alignment = Alignment(horizontal='center', vertical='center')
    ws6.row_dimensions[1].height = 25
    
    row = 3
    headers = ["Característica", "Sentinel-2", "NAIP", "NLCD", "Bags"]
    for col, header in enumerate(headers, 1):
        cell = ws6.cell(row=row, column=col)
        cell.value = header
        cell.fill = subheader_fill
        cell.font = subheader_font
        cell.border = border
        cell.alignment = Alignment(horizontal='center', vertical='center')
    
    comparisons = [
        ["Resolución", "10-60m", "1m", "30m", "32×32 píx (32m)"],
        ["Cobertura", "Global", "USA CONUS", "USA CONUS", "Local (10m×10m)"],
        ["Bandas", "11 espectrales", "4 (RGBI)", "1 (clasificación)", "4 (RGBI)"],
        ["Tamaño típico", "1-2 GB", "500-800 MB", "200 MB", "512 KB"],
        ["Ground truth", "❌", "❌", "✅", "✅ (desde NLCD)"],
        ["Uso en HACK", "Base para obtener patches", "Fuente de patches", "Ground truth", "Entrada del modelo"],
        ["Actualización", "5 días (global)", "1-2 años", "Anual", "Generado"],
        ["Gratuito", "✅", "✅", "✅", "✅"],
    ]
    
    for comp_data in comparisons:
        row += 1
        for col, value in enumerate(comp_data, 1):
            cell = ws6.cell(row=row, column=col)
            cell.value = value
            cell.border = border
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            if col > 1:
                cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
    
    for col in range(1, 6):
        ws6.column_dimensions[get_column_letter(col)].width = 20
    
    # ========================================================================
    # Hoja 7: Pipeline
    # ========================================================================
    ws7 = wb.create_sheet("Pipeline")
    
    ws7['A1'] = "PIPELINE DE PROCESAMIENTO"
    ws7['A1'].font = Font(bold=True, size=14, color="FFFFFF")
    ws7['A1'].fill = header_fill
    ws7.merge_cells('A1:C1')
    ws7['A1'].alignment = Alignment(horizontal='center', vertical='center')
    ws7.row_dimensions[1].height = 25
    
    row = 3
    headers = ["Paso", "Entrada", "Salida", "Descripción"]
    for col, header in enumerate(headers, 1):
        cell = ws7.cell(row=row, column=col)
        cell.value = header
        cell.fill = subheader_fill
        cell.font = subheader_font
        cell.border = border
    
    pipeline = [
        [1, "Descargar OData", "Sentinel-2 + NAIP + NLCD", "Descargar imágenes vía Copernicus OData API"],
        [2, "Alinear resoluciones", "Imágenes raw", "Resamplear a resolución común"],
        [3, "Extraer patches", "NAIP 10×10m", "Patches 32×32 píxeles"],
        [4, "Calcular proporciones", "NLCD región", "Proporciones [veg, urbano, agua, suelo]"],
        [5, "Crear bag", "Patches + proporciones", "Archivo .npz comprimido"],
        [6, "Guardar dataset", "Bags", "Directorio data/processed/bags/"],
        [7, "Train/Val/Test split", "Dataset completo", "Splits 70/15/15"],
        [8, "Entrenar modelo", "Bags + proporciones", "Modelo entrenado (.pt)"],
        [9, "Evaluar", "Datos test", "Métricas (R², RMSE, etc.)"],
        [10, "Inferencia", "Nueva imagen", "Mapa de clasificación pixel"],
    ]
    
    for step_data in pipeline:
        row += 1
        for col, value in enumerate(step_data, 1):
            cell = ws7.cell(row=row, column=col)
            cell.value = value
            cell.border = border
            if col == 1:
                cell.alignment = Alignment(horizontal='center', vertical='center')
            else:
                cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
    
    ws7.column_dimensions['A'].width = 8
    ws7.column_dimensions['B'].width = 20
    ws7.column_dimensions['C'].width = 20
    ws7.column_dimensions['D'].width = 35
    
    # Guardar archivo en Desktop con timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = Path.home() / "Desktop" / f"HACK_Dataset_Especificaciones_{timestamp}.xlsx"
    wb.save(output_path)
    
    print(f"✅ Excel actualizado: {output_path.name}")
    print(f"\n📊 Hojas incluidas:")
    print(f"  1. Resumen General")
    print(f"  2. Sentinel-2 (detallado)")
    print(f"  3. NAIP")
    print(f"  4. NLCD")
    print(f"  5. Bags (Procesados)")
    print(f"  6. Comparativa")
    print(f"  7. Pipeline")
    
    return output_path


if __name__ == "__main__":
    create_excel()
