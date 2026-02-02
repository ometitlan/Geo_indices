/*
 * HACK SPECTRAL UNMIXING - Script Simplificado de Exportación
 * ============================================================
 *
 * INSTRUCCIONES:
 * 1. Copiar TODO este código
 * 2. Pegar en https://code.earthengine.google.com/
 * 3. Hacer clic en "Run"
 * 4. Ir a pestaña "Tasks" (arriba derecha)
 * 5. Hacer clic en "RUN" en cada tarea
 */

// ============================================================================
// ÁREA DE ESTUDIO - Valle de San Joaquín, California
// ============================================================================
var aoi = ee.Geometry.Rectangle([-120.2, 36.6, -119.6, 37.1]);

Map.centerObject(aoi, 10);
Map.addLayer(aoi, {color: 'red'}, 'AOI');

// ============================================================================
// SENTINEL-2 - Mosaico de verano 2023
// ============================================================================
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate('2023-06-01', '2023-09-30')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
    .median()
    .clip(aoi);

// Añadir índices
var ndvi = s2.normalizedDifference(['B8', 'B4']).rename('NDVI');
var ndwi = s2.normalizedDifference(['B3', 'B8']).rename('NDWI');
var s2Final = s2.addBands([ndvi, ndwi]);

Map.addLayer(s2Final, {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'Sentinel-2 RGB');

print('Sentinel-2 listo');

// ============================================================================
// NLCD 2021 - Remapeado a 4 clases
// ============================================================================
var nlcd = ee.Image('USGS/NLCD_RELEASES/2021_REL/NLCD/2021')
    .select('landcover')
    .clip(aoi);

// Mapeo: 0=Vegetación, 1=Suelo, 2=Agua, 3=Urbano
var fromValues = [11, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82];
var toValues   = [2,  3,  3,  3,  3,  1,  0,  0,  0,  0,  0,  0,  0];

var nlcd4 = nlcd.remap(fromValues, toValues, 0).rename('class').toByte();

var palette = ['228B22', '8B4513', '1E90FF', '808080'];
Map.addLayer(nlcd4, {min: 0, max: 3, palette: palette}, 'NLCD 4 Clases');

print('NLCD listo');

// ============================================================================
// NAIP - Subregión (área pequeña para no exceder límites)
// ============================================================================
var naipRegion = ee.Geometry.Rectangle([-119.95, 36.80, -119.85, 36.90]);

var naip = ee.ImageCollection('USDA/NAIP/DOQQ')
    .filterBounds(naipRegion)
    .filterDate('2020-01-01', '2023-12-31')
    .mosaic()
    .clip(naipRegion);

Map.addLayer(naip, {bands: ['R', 'G', 'B'], min: 0, max: 255}, 'NAIP RGB');

print('NAIP listo');

// ============================================================================
// EXPORTACIONES - Estas crean las tareas
// ============================================================================
var folder = 'HACK_SpectralUnmixing';
var crs = 'EPSG:32610';

// 1. Sentinel-2 (6 bandas útiles)
Export.image.toDrive({
  image: s2Final.select(['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI']).toFloat(),
  description: 'Export_Sentinel2',
  folder: folder,
  fileNamePrefix: 'sentinel2_mosaic',
  region: aoi,
  scale: 10,
  crs: crs,
  maxPixels: 1e13
});

// 2. NLCD 4 clases
Export.image.toDrive({
  image: nlcd4,
  description: 'Export_NLCD',
  folder: folder,
  fileNamePrefix: 'nlcd_4classes',
  region: aoi,
  scale: 30,
  crs: crs,
  maxPixels: 1e13
});

// 3. NAIP subregión
Export.image.toDrive({
  image: naip.toByte(),
  description: 'Export_NAIP',
  folder: folder,
  fileNamePrefix: 'naip_subregion',
  region: naipRegion,
  scale: 1,
  crs: crs,
  maxPixels: 1e13
});

// ============================================================================
// CONFIRMACIÓN
// ============================================================================
print('');
print('========================================');
print('SCRIPT EJECUTADO CORRECTAMENTE');
print('========================================');
print('');
print('SIGUIENTE PASO:');
print('1. Ve a la pestaña "Tasks" (arriba a la derecha)');
print('2. Verás 3 tareas pendientes:');
print('   - Export_Sentinel2');
print('   - Export_NLCD');
print('   - Export_NAIP');
print('3. Haz clic en "RUN" en cada una');
print('4. Los archivos se guardarán en Google Drive/HACK_SpectralUnmixing/');
print('========================================');
