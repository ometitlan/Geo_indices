#!/usr/bin/env python3
"""
Generar Excel: Inventario de Imágenes del Dataset
==================================================

Crea un Excel detallado con todas las imágenes generadas (142 total).
"""

import pandas as pd
import rasterio
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

def get_image_info(filepath):
    """Extrae información de una imagen GeoTIFF"""
    info = {
        'Nombre': filepath.name,
    }
    
    try:
        with rasterio.open(filepath) as src:
            info['Ancho (px)'] = src.width
            info['Alto (px)'] = src.height
            info['Bandas'] = src.count
            info['CRS'] = str(src.crs)
            
            # Tamaño de archivo
            size_mb = filepath.stat().st_size / (1024 * 1024)
            info['Tamaño (MB)'] = round(size_mb, 2)
            
            # Lectura de datos para estadísticas
            data = src.read()
            info['Mín'] = int(data.min())
            info['Máx'] = int(data.max())
            info['Promedio'] = round(float(data.mean()), 1)
    except Exception as e:
        info['Error'] = str(e)
    
    return info

def main():
    print("\n" + "="*80)
    print("GENERADOR DE EXCEL - Inventario de Dataset")
    print("="*80)
    
    # Recolectar información
    all_data = []
    
    types_info = {
        'nlcd': {'nombre': 'NLCD 2021', 'descripcion': 'Etiquetas de cobertura terrestre (30m)'},
        'sentinel2': {'nombre': 'Sentinel-2 L2A', 'descripcion': 'Imagen multispectral (10m, 11 bandas)'},
        'naip': {'nombre': 'NAIP', 'descripcion': 'Imagen aérea 4-bandas (1m)'}
    }
    
    for data_type, type_info in types_info.items():
        type_dir = DATA_DIR / data_type
        files = sorted(type_dir.glob("*.tif"))
        
        print(f"\nProcesando {type_info['nombre']}: {len(files)} archivos...")
        
        for filepath in files:
            info = get_image_info(filepath)
            info['Tipo'] = type_info['nombre']
            info['Descripción'] = type_info['descripcion']
            all_data.append(info)
    
    df = pd.DataFrame(all_data)
    
    # Crear Excel
    output_path = Path.home() / "Desktop" / f"HACK_Dataset_Inventario_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    
    print(f"\nCreando Excel: {output_path.name}")
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Hoja 1: Todas las imágenes
        df_sorted = df.sort_values(['Tipo', 'Nombre'])
        df_sorted.to_excel(writer, sheet_name='Inventario Completo', index=False)
        
        # Hoja 2: Resumen por tipo
        summary = df.groupby('Tipo').agg({
            'Nombre': 'count',
            'Ancho (px)': 'mean',
            'Alto (px)': 'mean',
            'Bandas': 'first',
            'Tamaño (MB)': 'sum'
        }).round(2)
        summary.columns = ['Cantidad', 'Ancho promedio (px)', 'Alto promedio (px)', 'Bandas', 'Tamaño total (MB)']
        summary.to_excel(writer, sheet_name='Resumen', index=True)
        
        # Hoja 3: Solo NLCD
        df_nlcd = df[df['Tipo'] == 'NLCD 2021'].sort_values('Nombre')
        df_nlcd.to_excel(writer, sheet_name='NLCD', index=False)
        
        # Hoja 4: Solo Sentinel-2
        df_s2 = df[df['Tipo'] == 'Sentinel-2 L2A'].sort_values('Nombre')
        df_s2.to_excel(writer, sheet_name='Sentinel-2', index=False)
        
        # Hoja 5: Solo NAIP
        df_naip = df[df['Tipo'] == 'NAIP'].sort_values('Nombre')
        df_naip.to_excel(writer, sheet_name='NAIP', index=False)
        
        # Formatear Excel
        workbook = writer.book
        for sheet in workbook.sheetnames:
            ws = workbook[sheet]
            for column in ws.columns:
                max_length = 0
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                ws.column_dimensions[column[0].column_letter].width = adjusted_width
    
    # Resumen
    print("\n" + "="*80)
    print("RESUMEN DEL DATASET")
    print("="*80)
    
    nlcd_files = len(df[df['Tipo'] == 'NLCD 2021'])
    s2_files = len(df[df['Tipo'] == 'Sentinel-2 L2A'])
    naip_files = len(df[df['Tipo'] == 'NAIP'])
    
    total_files = len(df)
    total_size = df['Tamaño (MB)'].sum()
    
    print(f"\n📁 NLCD: {nlcd_files} archivos")
    print(f"   Tamaño: {df[df['Tipo'] == 'NLCD 2021']['Tamaño (MB)'].sum():.1f} MB")
    
    print(f"\n📡 Sentinel-2: {s2_files} archivos")
    print(f"   Tamaño: {df[df['Tipo'] == 'Sentinel-2 L2A']['Tamaño (MB)'].sum():.1f} MB")
    
    print(f"\n✈️ NAIP: {naip_files} archivos")
    print(f"   Tamaño: {df[df['Tipo'] == 'NAIP']['Tamaño (MB)'].sum():.1f} MB")
    
    print(f"\n💾 TOTAL:")
    print(f"   Archivos: {total_files}")
    print(f"   Tamaño: {total_size:.1f} MB ({total_size/1024:.2f} GB)")
    
    print(f"\n✅ Excel guardado en Desktop:")
    print(f"   {output_path.name}")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
