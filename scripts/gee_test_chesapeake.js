/*
 * HACK SPECTRAL UNMIXING - Test Set: Chesapeake Bay, Maryland
 * ============================================================
 *
 * PROPOSITO:
 *   Conjunto de TEST independiente. Esta region NO se uso en
 *   entrenamiento ni validacion. Contiene las 4 clases:
 *     - Vegetacion: Bosques de Maryland (oeste)
 *     - Suelo: Agricultura del condado de Anne Arundel
 *     - Agua: Bahia de Chesapeake + rios
 *     - Urbano: Baltimore + Annapolis
 *
 * INSTRUCCIONES:
 *   1. Copiar TODO este codigo en https://code.earthengine.google.com/
 *   2. Hacer clic en "Run"
 *   3. Ir a pestana "Tasks" (arriba derecha)
 *   4. Hacer clic en "RUN" en cada tarea
 *   5. Los archivos se guardan en Google Drive/HACK_Test_Chesapeake/
 */

// ============================================================================
// AREA DE ESTUDIO - Chesapeake Bay, Maryland
// ============================================================================
// Cubre: Baltimore (urbano), Chesapeake Bay (agua),
//        bosques al oeste, agricultura al sur
var aoi = ee.Geometry.Rectangle([-76.85, 38.85, -76.25, 39.40]);

Map.centerObject(aoi, 10);
Map.addLayer(aoi, {color: 'red'}, 'AOI - Chesapeake Test');

// ============================================================================
// SENTINEL-2 - Mosaico de verano 2023
// ============================================================================
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate('2023-06-01', '2023-09-30')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
    .median()
    .clip(aoi);

// Indices espectrales
var ndvi = s2.normalizedDifference(['B8', 'B4']).rename('NDVI');
var ndwi = s2.normalizedDifference(['B3', 'B8']).rename('NDWI');
var s2Final = s2.addBands([ndvi, ndwi]);

Map.addLayer(s2Final, {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'Sentinel-2 RGB');
Map.addLayer(ndvi, {min: -0.2, max: 0.8, palette: ['red', 'yellow', 'green']}, 'NDVI');

print('Sentinel-2 listo - Chesapeake Bay');
print('Bandas:', s2Final.bandNames());

// ============================================================================
// NLCD 2021 - Remapeado a 4 clases
// ============================================================================
var nlcd = ee.Image('USGS/NLCD_RELEASES/2021_REL/NLCD/2021')
    .select('landcover')
    .clip(aoi);

// Mapeo consistente con entrenamiento:
//   0 = Vegetacion (bosques, arbustos, pastizales, cultivos)
//   1 = Suelo (suelo desnudo, roca)
//   2 = Agua (cuerpos de agua)
//   3 = Urbano (desarrollado)
var fromValues = [11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 51, 52, 71, 72, 73, 74, 81, 82, 90, 95];
var toValues   = [2,  1,  3,  3,  3,  3,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0];

var nlcd4 = nlcd.remap(fromValues, toValues, 0).rename('class').toByte();

// Visualizacion
var palette = ['228B22', '8B4513', '1E90FF', '808080'];
var classNames = ['Vegetacion', 'Suelo', 'Agua', 'Urbano'];
Map.addLayer(nlcd4, {min: 0, max: 3, palette: palette}, 'NLCD 4 Clases');

// Calcular proporciones de cada clase en el AOI
var classAreas = nlcd4.eq(0).rename('vegetacion')
    .addBands(nlcd4.eq(1).rename('suelo'))
    .addBands(nlcd4.eq(2).rename('agua'))
    .addBands(nlcd4.eq(3).rename('urbano'));

var stats = classAreas.reduceRegion({
  reducer: ee.Reducer.mean(),
  geometry: aoi,
  scale: 30,
  maxPixels: 1e9
});

print('--- Proporciones en AOI ---');
print('Vegetacion:', stats.get('vegetacion'));
print('Suelo:', stats.get('suelo'));
print('Agua:', stats.get('agua'));
print('Urbano:', stats.get('urbano'));

print('NLCD listo');

// ============================================================================
// NAIP - Subregion (Annapolis: transicion agua-urbano-bosque)
// ============================================================================
var naipRegion = ee.Geometry.Rectangle([-76.55, 38.95, -76.45, 39.05]);

var naip = ee.ImageCollection('USDA/NAIP/DOQQ')
    .filterBounds(naipRegion)
    .filterDate('2020-01-01', '2023-12-31')
    .mosaic()
    .clip(naipRegion);

Map.addLayer(naip, {bands: ['R', 'G', 'B'], min: 0, max: 255}, 'NAIP RGB (Annapolis)');
Map.addLayer(naipRegion, {color: 'yellow'}, 'NAIP Region');

print('NAIP listo - Subregion Annapolis');

// ============================================================================
// EXPORTACIONES
// ============================================================================
var folder = 'HACK_Test_Chesapeake';
var crs = 'EPSG:32618';  // UTM Zone 18N (Maryland)

// 1. Sentinel-2 (6 bandas: B2, B3, B4, B8, NDVI, NDWI)
Export.image.toDrive({
  image: s2Final.select(['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI']).toFloat(),
  description: 'Test_Sentinel2_Chesapeake',
  folder: folder,
  fileNamePrefix: 'sentinel2_chesapeake_test',
  region: aoi,
  scale: 10,
  crs: crs,
  maxPixels: 1e13
});

// 2. NLCD 4 clases
Export.image.toDrive({
  image: nlcd4,
  description: 'Test_NLCD_Chesapeake',
  folder: folder,
  fileNamePrefix: 'nlcd_chesapeake_test',
  region: aoi,
  scale: 30,
  crs: crs,
  maxPixels: 1e13
});

// 3. NAIP subregion (Annapolis)
Export.image.toDrive({
  image: naip.toByte(),
  description: 'Test_NAIP_Chesapeake',
  folder: folder,
  fileNamePrefix: 'naip_chesapeake_test',
  region: naipRegion,
  scale: 1,
  crs: crs,
  maxPixels: 1e13
});

// 4. Mascara de proporciones por pixel (para calcular ground truth)
//    Cada banda = proporcion binaria de esa clase (0 o 1)
Export.image.toDrive({
  image: classAreas.toFloat(),
  description: 'Test_Proporciones_Chesapeake',
  folder: folder,
  fileNamePrefix: 'proporciones_chesapeake_test',
  region: aoi,
  scale: 30,
  crs: crs,
  maxPixels: 1e13
});

// ============================================================================
// CONFIRMACION
// ============================================================================
print('');
print('========================================');
print('SCRIPT EJECUTADO CORRECTAMENTE');
print('========================================');
print('');
print('REGION: Chesapeake Bay, Maryland');
print('PROPOSITO: Conjunto de TEST independiente');
print('');
print('Regiones de ENTRENAMIENTO (NO incluidas aqui):');
print('  - California Central (San Joaquin)');
print('  - Austin, Texas');
print('  - Orlando, Florida');
print('  - Denver, Colorado');
print('  - Hudson Valley, New York');
print('');
print('SIGUIENTE PASO:');
print('1. Ve a la pestana "Tasks" (arriba a la derecha)');
print('2. Veras 4 tareas pendientes:');
print('   - Test_Sentinel2_Chesapeake');
print('   - Test_NLCD_Chesapeake');
print('   - Test_NAIP_Chesapeake');
print('   - Test_Proporciones_Chesapeake');
print('3. Haz clic en "RUN" en cada una');
print('4. Archivos en Google Drive/HACK_Test_Chesapeake/');
print('========================================');
