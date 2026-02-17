/*
 * HACK SPECTRAL UNMIXING - Descarga de Nuevas Regiones de Entrenamiento
 * =====================================================================
 *
 * 6 nuevas regiones para mejorar la base de datos de entrenamiento.
 * Seleccionadas para cubrir las brechas detectadas en el test de
 * Chesapeake Bay (agua no detectada, urbano sobreestimado).
 *
 * Regiones EXISTENTES (NO incluidas aqui):
 *   - California Central (San Joaquin)
 *   - Austin, Texas
 *   - Orlando, Florida
 *   - Denver, Colorado
 *   - Hudson Valley, New York
 *
 * NUEVAS regiones (este script):
 *   1. Puget Sound / Seattle, WA     - Bahia + bosques coniferas + urbano
 *   2. Delta Mississippi / NOLA, LA   - Humedales + rio + golfo + urbano
 *   3. Great Salt Lake / SLC, UT      - Lago enorme + desierto + urbano
 *   4. Everglades / Miami, FL         - Humedales tropicales + costa + urbano
 *   5. Phoenix, AZ                    - Desierto + megaciudad
 *   6. Charleston, SC                 - Marismas + islas barrera + bosque + urbano
 *
 * INSTRUCCIONES:
 *   1. Copiar TODO en https://code.earthengine.google.com/
 *   2. Hacer clic en "Run"
 *   3. Ir a "Tasks" -> ejecutar las 12 tareas (2 por region)
 *   4. Archivos se guardan en Google Drive/HACK_Nuevas_Regiones/
 *
 * NOTA: Son 12 exportaciones. GEE puede tardar 30-60 min en total.
 */

// ============================================================================
// DEFINICION DE REGIONES
// ============================================================================

var regiones = {

  // 1. PUGET SOUND / SEATTLE, WASHINGTON
  // Aporta: Gran bahia salada, bosques densos de coniferas, urbano costero
  seattle: {
    name: 'Seattle / Puget Sound',
    aoi: ee.Geometry.Rectangle([-122.50, 47.40, -122.00, 47.80]),
    crs: 'EPSG:32610',  // UTM 10N
    description: 'Bahia + bosque coniferas + urbano costero'
  },

  // 2. DELTA DEL MISSISSIPPI / NEW ORLEANS, LOUISIANA
  // Aporta: Humedales extensos, rio Mississippi, Golfo de Mexico, urbano
  nola: {
    name: 'New Orleans / Delta Mississippi',
    aoi: ee.Geometry.Rectangle([-90.30, 29.80, -89.70, 30.20]),
    crs: 'EPSG:32615',  // UTM 15N
    description: 'Humedales + rio + golfo + urbano'
  },

  // 3. GREAT SALT LAKE / SALT LAKE CITY, UTAH
  // Aporta: Mayor lago salado de USA, desierto de sal, urbano en valle
  saltlake: {
    name: 'Salt Lake City / Great Salt Lake',
    aoi: ee.Geometry.Rectangle([-112.30, 40.60, -111.70, 41.10]),
    crs: 'EPSG:32612',  // UTM 12N
    description: 'Lago enorme + desierto sal + urbano'
  },

  // 4. EVERGLADES / MIAMI, FLORIDA
  // Aporta: Humedales tropicales, costa atlantica, manglar, urbano denso
  miami: {
    name: 'Miami / Everglades',
    aoi: ee.Geometry.Rectangle([-80.60, 25.50, -80.10, 26.00]),
    crs: 'EPSG:32617',  // UTM 17N
    description: 'Humedales tropicales + costa + urbano denso'
  },

  // 5. PHOENIX, ARIZONA
  // Aporta: Desierto extenso, suelo desnudo, megaciudad, vegetacion minima
  phoenix: {
    name: 'Phoenix, Arizona',
    aoi: ee.Geometry.Rectangle([-112.20, 33.30, -111.70, 33.65]),
    crs: 'EPSG:32612',  // UTM 12N
    description: 'Desierto + megaciudad + suelo desnudo'
  },

  // 6. CHARLESTON, SOUTH CAROLINA
  // Aporta: Marismas tidales, islas barrera, bosque costero, urbano historico
  charleston: {
    name: 'Charleston, SC',
    aoi: ee.Geometry.Rectangle([-80.10, 32.60, -79.70, 32.95]),
    crs: 'EPSG:32617',  // UTM 17N
    description: 'Marismas + islas barrera + bosque costero + urbano'
  }
};

// ============================================================================
// CONFIGURACION COMUN
// ============================================================================

var folder = 'HACK_Nuevas_Regiones';

// NLCD: Remapeo a 4 clases (consistente con entrenamiento)
//   0 = Vegetacion, 1 = Suelo, 2 = Agua, 3 = Urbano
var nlcdFromValues = [11, 12, 21, 22, 23, 24, 31, 41, 42, 43,
                      51, 52, 71, 72, 73, 74, 81, 82, 90, 95];
var nlcdToValues   = [2,  1,  3,  3,  3,  3,  1,  0,  0,  0,
                      0,  0,  0,  0,  0,  0,  0,  0,  0,  0];

var palette = ['228B22', '8B4513', '1E90FF', '808080'];
var classNames = ['Vegetacion', 'Suelo', 'Agua', 'Urbano'];

// ============================================================================
// FUNCION DE PROCESAMIENTO POR REGION
// ============================================================================

function procesarRegion(key, region) {

  var aoi = region.aoi;
  var crs = region.crs;
  var prefix = key;

  // --- NAIP ---
  var naip = ee.ImageCollection('USDA/NAIP/DOQQ')
      .filterBounds(aoi)
      .filterDate('2020-01-01', '2023-12-31')
      .mosaic()
      .clip(aoi);

  // --- NLCD 2021 ---
  var nlcd = ee.Image('USGS/NLCD_RELEASES/2021_REL/NLCD/2021')
      .select('landcover')
      .clip(aoi);

  var nlcd4 = nlcd.remap(nlcdFromValues, nlcdToValues, 0)
      .rename('class')
      .toByte();

  // --- Estadisticas de clase ---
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

  print('--- ' + region.name + ' ---');
  print('  ' + region.description);
  print('  Vegetacion:', stats.get('vegetacion'));
  print('  Suelo:', stats.get('suelo'));
  print('  Agua:', stats.get('agua'));
  print('  Urbano:', stats.get('urbano'));

  // --- Visualizacion ---
  Map.addLayer(nlcd4.clip(aoi), {min: 0, max: 3, palette: palette},
               key + ' NLCD 4 clases', false);

  Map.addLayer(naip.clip(aoi), {bands: ['R', 'G', 'B'], min: 0, max: 255},
               key + ' NAIP RGB', false);

  // --- Exportar NAIP (4 bandas, 1m) ---
  Export.image.toDrive({
    image: naip.toByte(),
    description: 'NAIP_' + prefix,
    folder: folder,
    fileNamePrefix: 'naip_' + prefix,
    region: aoi,
    scale: 1,
    crs: crs,
    maxPixels: 1e13
  });

  // --- Exportar NLCD 4 clases (30m) ---
  Export.image.toDrive({
    image: nlcd4,
    description: 'NLCD_' + prefix,
    folder: folder,
    fileNamePrefix: 'nlcd_' + prefix,
    region: aoi,
    scale: 30,
    crs: crs,
    maxPixels: 1e13
  });
}

// ============================================================================
// PROCESAR TODAS LAS REGIONES
// ============================================================================

Map.setCenter(-98.0, 38.0, 4);  // Vista general USA

print('========================================');
print('HACK - NUEVAS REGIONES DE ENTRENAMIENTO');
print('========================================');
print('');

procesarRegion('seattle', regiones.seattle);
procesarRegion('nola', regiones.nola);
procesarRegion('saltlake', regiones.saltlake);
procesarRegion('miami', regiones.miami);
procesarRegion('phoenix', regiones.phoenix);
procesarRegion('charleston', regiones.charleston);

// ============================================================================
// RESUMEN
// ============================================================================

print('');
print('========================================');
print('SCRIPT EJECUTADO CORRECTAMENTE');
print('========================================');
print('');
print('TAREAS GENERADAS: 12 (2 por region)');
print('');
print('  Region           | NAIP (1m)      | NLCD (30m)');
print('  -----------------+----------------+-----------');
print('  Seattle/Puget    | NAIP_seattle   | NLCD_seattle');
print('  New Orleans      | NAIP_nola      | NLCD_nola');
print('  Salt Lake City   | NAIP_saltlake  | NLCD_saltlake');
print('  Miami/Everglades | NAIP_miami     | NLCD_miami');
print('  Phoenix          | NAIP_phoenix   | NLCD_phoenix');
print('  Charleston       | NAIP_charleston| NLCD_charleston');
print('');
print('SIGUIENTE PASO:');
print('1. Ve a la pestana "Tasks"');
print('2. Ejecuta las 12 tareas (RUN en cada una)');
print('3. Archivos se guardan en Google Drive/' + folder + '/');
print('');
print('NOTA: Las exportaciones NAIP a 1m pueden ser grandes.');
print('Si alguna falla por tamano, reducir el AOI o usar scale: 2');
print('========================================');
