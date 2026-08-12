/*
 * E0 - Exportar NAIP + NLCD para inspeccion visual y empalme espacial
 * ===================================================================
 *
 * Uso:
 *   1. Abrir https://code.earthengine.google.com/
 *   2. Pegar este archivo.
 *   3. Ejecutar Run.
 *   4. En la pestana Tasks, ejecutar las tareas de exportacion.
 *   5. Descargar los GeoTIFFs desde Google Drive.
 *   6. Organizar con:
 *        python scripts/e0/organize_gee_e0_exports.py --source <carpeta_descargas>
 *
 * Salida esperada por region:
 *   e0_<region>_naip.tif
 *   e0_<region>_nlcd.tif
 *   e0_<region>_nlcd_raw.tif  (opcional para E2/multiclase)
 *
 * El notebook espera finalmente:
 *   data/raw/e0/<region>/naip.tif
 *   data/raw/e0/<region>/nlcd.tif
 *   data/raw/e0/<region>/nlcd_raw.tif
 */

// ---------------------------------------------------------------------------
// Configuracion
// ---------------------------------------------------------------------------

var DRIVE_FOLDER = 'HACK_E0_NAIP_NLCD';

// Modo actual: backfill de NLCD raw para preparar E2/multiclase.
// Cambia EXPORT_NAIP o EXPORT_NLCD4 a true solo si necesitas reexportarlos.
var EXPORT_NAIP = false;
var EXPORT_NLCD4 = false;
var EXPORT_NLCD_RAW = true;

// Regiones pequenas para no explotar el tamano de NAIP a 1 m.
// Cada AOI esta pensado para inspeccion, no para entrenamiento final.
var REGIONS = {
  san_joaquin: {
    label: 'San Joaquin / Fresno edge',
    aoi: ee.Geometry.Rectangle([-119.86, 36.70, -119.83, 36.73]),
    crs: 'EPSG:32611',
    notes: 'Agricultura + borde urbano'
  },
  phoenix: {
    label: 'Phoenix urban desert',
    aoi: ee.Geometry.Rectangle([-112.10, 33.44, -112.07, 33.47]),
    crs: 'EPSG:32612',
    notes: 'Urbano + suelo desnudo'
  },
  nola: {
    label: 'New Orleans water urban',
    aoi: ee.Geometry.Rectangle([-90.08, 29.93, -90.05, 29.96]),
    crs: 'EPSG:32615',
    notes: 'Urbano + agua + humedales'
  },
  soil_white_sands_nm: {
    label: 'White Sands / gypsum dunes',
    aoi: ee.Geometry.Rectangle([-106.36, 32.78, -106.33, 32.81]),
    crs: 'EPSG:32613',
    notes: 'Candidato suelo: dunas/suelo desnudo NLCD 31'
  },
  soil_bonneville_ut: {
    label: 'Bonneville Salt Flats',
    aoi: ee.Geometry.Rectangle([-113.91, 40.74, -113.88, 40.77]),
    crs: 'EPSG:32612',
    notes: 'Candidato suelo: salar/playa NLCD 31'
  },
  soil_imperial_dunes_ca: {
    label: 'Imperial Sand Dunes / Glamis',
    aoi: ee.Geometry.Rectangle([-115.12, 32.97, -115.09, 33.00]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: dunas NLCD 31'
  },
  soil_black_rock_nv: {
    label: 'Black Rock Desert playa',
    aoi: ee.Geometry.Rectangle([-119.10, 40.84, -119.07, 40.87]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: playa/desierto NLCD 31'
  },
  soil_morenci_mine_az: {
    label: 'Morenci open-pit mine',
    aoi: ee.Geometry.Rectangle([-109.36, 33.04, -109.33, 33.07]),
    crs: 'EPSG:32612',
    notes: 'Candidato suelo: mina/corte abierto NLCD 31'
  },
  water_salton_sea_ca: {
    label: 'Salton Sea shore',
    aoi: ee.Geometry.Rectangle([-115.91, 33.28, -115.88, 33.31]),
    crs: 'EPSG:32611',
    notes: 'Candidato agua: lago + costa/suelo'
  },
  water_lake_mead_nv: {
    label: 'Lake Mead shore',
    aoi: ee.Geometry.Rectangle([-114.82, 36.05, -114.79, 36.08]),
    crs: 'EPSG:32611',
    notes: 'Candidato agua: embalse + suelo desnudo'
  },
  water_great_salt_lake_ut: {
    label: 'Great Salt Lake shore',
    aoi: ee.Geometry.Rectangle([-112.21, 40.77, -112.18, 40.80]),
    crs: 'EPSG:32612',
    notes: 'Candidato agua: lago + salar'
  },
  water_okeechobee_fl: {
    label: 'Lake Okeechobee edge',
    aoi: ee.Geometry.Rectangle([-80.87, 26.91, -80.84, 26.94]),
    crs: 'EPSG:32617',
    notes: 'Candidato agua: lago + vegetacion/humedal'
  },
  water_lake_erie_oh: {
    label: 'Lake Erie shoreline',
    aoi: ee.Geometry.Rectangle([-82.77, 41.49, -82.74, 41.52]),
    crs: 'EPSG:32617',
    notes: 'Candidato agua: costa lacustre + urbano/vegetacion'
  },
  vegetation_iowa_cropland: {
    label: 'Iowa cropland grid',
    aoi: ee.Geometry.Rectangle([-93.75, 42.00, -93.72, 42.03]),
    crs: 'EPSG:32615',
    notes: 'Candidato vegetacion: agricultura intensiva'
  },
  vegetation_mississippi_forest: {
    label: 'Mississippi pine/hardwood forest',
    aoi: ee.Geometry.Rectangle([-89.30, 32.35, -89.27, 32.38]),
    crs: 'EPSG:32616',
    notes: 'Candidato vegetacion: bosque'
  },
  vegetation_willamette_orchard: {
    label: 'Willamette Valley agriculture',
    aoi: ee.Geometry.Rectangle([-122.95, 44.95, -122.92, 44.98]),
    crs: 'EPSG:32610',
    notes: 'Candidato vegetacion: agricultura/huertos'
  },
  vegetation_everglades_wetland: {
    label: 'Everglades wetland vegetation',
    aoi: ee.Geometry.Rectangle([-80.75, 26.20, -80.72, 26.23]),
    crs: 'EPSG:32617',
    notes: 'Candidato vegetacion: humedal/herbaceo'
  },
  urban_los_angeles_ca: {
    label: 'Los Angeles dense urban',
    aoi: ee.Geometry.Rectangle([-118.30, 34.04, -118.27, 34.07]),
    crs: 'EPSG:32611',
    notes: 'Candidato urbano: tejido urbano denso'
  },
  urban_chicago_il: {
    label: 'Chicago dense urban',
    aoi: ee.Geometry.Rectangle([-87.66, 41.86, -87.63, 41.89]),
    crs: 'EPSG:32616',
    notes: 'Candidato urbano: ciudad densa'
  },
  urban_houston_tx: {
    label: 'Houston urban/suburban',
    aoi: ee.Geometry.Rectangle([-95.39, 29.75, -95.36, 29.78]),
    crs: 'EPSG:32615',
    notes: 'Candidato urbano: urbano/suburbano'
  },
  urban_manhattan_ny: {
    label: 'Manhattan dense urban',
    aoi: ee.Geometry.Rectangle([-74.01, 40.74, -73.98, 40.77]),
    crs: 'EPSG:32618',
    notes: 'Candidato urbano: ciudad densa + agua cercana'
  },
  soil_death_valley_ca: {
    label: 'Death Valley alluvial fan',
    aoi: ee.Geometry.Rectangle([-116.86, 36.45, -116.83, 36.48]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: abanico aluvial/barren land'
  },
  soil_bingham_mine_ut: {
    label: 'Bingham Canyon Mine',
    aoi: ee.Geometry.Rectangle([-112.16, 40.50, -112.13, 40.53]),
    crs: 'EPSG:32612',
    notes: 'Candidato suelo: mina/corte abierto'
  },
  soil_hibbing_mine_mn: {
    label: 'Hibbing iron mine',
    aoi: ee.Geometry.Rectangle([-92.95, 47.44, -92.92, 47.47]),
    crs: 'EPSG:32615',
    notes: 'Candidato suelo: mina/corte abierto'
  },
  soil_lunar_crater_nv: {
    label: 'Lunar Crater volcanic field',
    aoi: ee.Geometry.Rectangle([-115.95, 38.40, -115.92, 38.43]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: terreno volcanico/desnudo'
  },
  water_chesapeake_md: {
    label: 'Chesapeake Bay shoreline',
    aoi: ee.Geometry.Rectangle([-76.43, 38.95, -76.40, 38.98]),
    crs: 'EPSG:32618',
    notes: 'Candidato agua: bahia + costa'
  },
  water_sacramento_delta_ca: {
    label: 'Sacramento Delta water/agriculture',
    aoi: ee.Geometry.Rectangle([-121.67, 38.05, -121.64, 38.08]),
    crs: 'EPSG:32610',
    notes: 'Candidato agua: canales + agricultura'
  },
  water_columbia_river_wa: {
    label: 'Columbia River urban edge',
    aoi: ee.Geometry.Rectangle([-122.78, 45.58, -122.75, 45.61]),
    crs: 'EPSG:32610',
    notes: 'Candidato agua: rio + urbano/vegetacion'
  },
  water_florida_keys_fl: {
    label: 'Florida Keys shallow water',
    aoi: ee.Geometry.Rectangle([-80.68, 24.90, -80.65, 24.93]),
    crs: 'EPSG:32617',
    notes: 'Candidato agua: costa/islas'
  },
  vegetation_nebraska_pivot: {
    label: 'Nebraska center-pivot cropland',
    aoi: ee.Geometry.Rectangle([-99.80, 41.50, -99.77, 41.53]),
    crs: 'EPSG:32614',
    notes: 'Candidato vegetacion: agricultura de pivote'
  },
  vegetation_arkansas_delta_cropland: {
    label: 'Arkansas Delta cropland',
    aoi: ee.Geometry.Rectangle([-91.20, 35.20, -91.17, 35.23]),
    crs: 'EPSG:32615',
    notes: 'Candidato vegetacion: cultivo de planicie aluvial'
  },
  vegetation_maine_forest: {
    label: 'Maine mixed forest',
    aoi: ee.Geometry.Rectangle([-69.30, 45.10, -69.27, 45.13]),
    crs: 'EPSG:32619',
    notes: 'Candidato vegetacion: bosque templado'
  },
  vegetation_california_vineyards: {
    label: 'Napa Valley vineyards',
    aoi: ee.Geometry.Rectangle([-122.37, 38.32, -122.34, 38.35]),
    crs: 'EPSG:32610',
    notes: 'Candidato vegetacion: vinedos/agricultura'
  },
  urban_seattle_wa: {
    label: 'Seattle dense urban',
    aoi: ee.Geometry.Rectangle([-122.34, 47.60, -122.31, 47.63]),
    crs: 'EPSG:32610',
    notes: 'Candidato urbano: ciudad densa + vegetacion'
  },
  urban_denver_co: {
    label: 'Denver urban core',
    aoi: ee.Geometry.Rectangle([-105.01, 39.74, -104.98, 39.77]),
    crs: 'EPSG:32613',
    notes: 'Candidato urbano: ciudad interior'
  },
  urban_atlanta_ga: {
    label: 'Atlanta urban core',
    aoi: ee.Geometry.Rectangle([-84.40, 33.74, -84.37, 33.77]),
    crs: 'EPSG:32616',
    notes: 'Candidato urbano: ciudad arbolada'
  },
  urban_miami_fl: {
    label: 'Miami dense urban',
    aoi: ee.Geometry.Rectangle([-80.22, 25.76, -80.19, 25.79]),
    crs: 'EPSG:32617',
    notes: 'Candidato urbano: ciudad densa + costa'
  },
  soil_mojave_dry_lake_ca: {
    label: 'Mojave dry lake',
    aoi: ee.Geometry.Rectangle([-117.87, 34.91, -117.84, 34.94]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: playa/lago seco'
  },
  soil_yucca_flat_nv: {
    label: 'Yucca Flat desert',
    aoi: ee.Geometry.Rectangle([-116.05, 37.05, -116.02, 37.08]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: desierto abierto'
  },
  soil_grants_mine_nm: {
    label: 'Grants mining district',
    aoi: ee.Geometry.Rectangle([-107.86, 35.43, -107.83, 35.46]),
    crs: 'EPSG:32613',
    notes: 'Candidato suelo: mina/suelo expuesto'
  },
  soil_powder_river_mine_wy: {
    label: 'Powder River coal mine',
    aoi: ee.Geometry.Rectangle([-105.29, 43.72, -105.26, 43.75]),
    crs: 'EPSG:32613',
    notes: 'Candidato suelo: mina a cielo abierto'
  },
  water_mississippi_river_la: {
    label: 'Mississippi River New Orleans',
    aoi: ee.Geometry.Rectangle([-90.16, 29.93, -90.13, 29.96]),
    crs: 'EPSG:32615',
    notes: 'Candidato agua: rio ancho + urbano'
  },
  water_detroit_river_mi: {
    label: 'Detroit River',
    aoi: ee.Geometry.Rectangle([-83.08, 42.30, -83.05, 42.33]),
    crs: 'EPSG:32617',
    notes: 'Candidato agua: rio + urbano industrial'
  },
  water_puget_sound_wa: {
    label: 'Puget Sound shoreline',
    aoi: ee.Geometry.Rectangle([-122.52, 47.60, -122.49, 47.63]),
    crs: 'EPSG:32610',
    notes: 'Candidato agua: costa + bosque/urbano'
  },
  water_lake_tahoe_ca: {
    label: 'Lake Tahoe west shore',
    aoi: ee.Geometry.Rectangle([-120.08, 39.08, -120.05, 39.11]),
    crs: 'EPSG:32610',
    notes: 'Candidato agua: lago claro + bosque'
  },
  vegetation_kansas_cropland: {
    label: 'Kansas cropland',
    aoi: ee.Geometry.Rectangle([-97.80, 38.50, -97.77, 38.53]),
    crs: 'EPSG:32614',
    notes: 'Candidato vegetacion: cultivos extensivos'
  },
  vegetation_vermont_forest: {
    label: 'Vermont forest',
    aoi: ee.Geometry.Rectangle([-72.90, 44.10, -72.87, 44.13]),
    crs: 'EPSG:32618',
    notes: 'Candidato vegetacion: bosque denso'
  },
  vegetation_georgia_forest: {
    label: 'Georgia forest',
    aoi: ee.Geometry.Rectangle([-83.60, 32.70, -83.57, 32.73]),
    crs: 'EPSG:32617',
    notes: 'Candidato vegetacion: bosque subtropical'
  },
  vegetation_yakima_orchard: {
    label: 'Yakima Valley orchards',
    aoi: ee.Geometry.Rectangle([-120.55, 46.55, -120.52, 46.58]),
    crs: 'EPSG:32610',
    notes: 'Candidato vegetacion: huertos/agricultura irrigada'
  },
  urban_philadelphia_pa: {
    label: 'Philadelphia dense urban',
    aoi: ee.Geometry.Rectangle([-75.18, 39.94, -75.15, 39.97]),
    crs: 'EPSG:32618',
    notes: 'Candidato urbano: ciudad densa'
  },
  urban_dallas_tx: {
    label: 'Dallas urban core',
    aoi: ee.Geometry.Rectangle([-96.81, 32.77, -96.78, 32.80]),
    crs: 'EPSG:32614',
    notes: 'Candidato urbano: ciudad/suburbio'
  },
  urban_las_vegas_nv: {
    label: 'Las Vegas urban desert',
    aoi: ee.Geometry.Rectangle([-115.18, 36.15, -115.15, 36.18]),
    crs: 'EPSG:32611',
    notes: 'Candidato urbano: urbano + desierto'
  },
  urban_minneapolis_mn: {
    label: 'Minneapolis urban core',
    aoi: ee.Geometry.Rectangle([-93.28, 44.97, -93.25, 45.00]),
    crs: 'EPSG:32615',
    notes: 'Candidato urbano: ciudad + parques'
  },
  soil_san_rafael_desert_ut: {
    label: 'San Rafael Desert',
    aoi: ee.Geometry.Rectangle([-110.90, 38.76, -110.87, 38.79]),
    crs: 'EPSG:32612',
    notes: 'Candidato suelo: desierto rocoso'
  },
  soil_red_desert_wy: {
    label: 'Wyoming Red Desert',
    aoi: ee.Geometry.Rectangle([-108.30, 41.80, -108.27, 41.83]),
    crs: 'EPSG:32612',
    notes: 'Candidato suelo: suelo desnudo/arido'
  },
  soil_yuma_desert_az: {
    label: 'Yuma desert',
    aoi: ee.Geometry.Rectangle([-114.35, 32.70, -114.32, 32.73]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: desierto bajo'
  },
  soil_soda_lake_ca: {
    label: 'Soda Lake playa',
    aoi: ee.Geometry.Rectangle([-119.95, 35.18, -119.92, 35.21]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: playa/salar'
  },
  water_hudson_river_ny: {
    label: 'Hudson River Manhattan',
    aoi: ee.Geometry.Rectangle([-73.98, 40.78, -73.95, 40.81]),
    crs: 'EPSG:32618',
    notes: 'Candidato agua: rio + urbano denso'
  },
  water_missouri_river_mo: {
    label: 'Missouri River St Louis edge',
    aoi: ee.Geometry.Rectangle([-90.72, 38.65, -90.69, 38.68]),
    crs: 'EPSG:32615',
    notes: 'Candidato agua: rio + planicie urbana'
  },
  water_lake_michigan_wi: {
    label: 'Lake Michigan Milwaukee shore',
    aoi: ee.Geometry.Rectangle([-87.90, 43.02, -87.87, 43.05]),
    crs: 'EPSG:32616',
    notes: 'Candidato agua: lago + urbano'
  },
  water_cape_cod_ma: {
    label: 'Cape Cod coast',
    aoi: ee.Geometry.Rectangle([-70.30, 41.68, -70.27, 41.71]),
    crs: 'EPSG:32619',
    notes: 'Candidato agua: costa + vegetacion'
  },
  vegetation_north_dakota_cropland: {
    label: 'North Dakota cropland',
    aoi: ee.Geometry.Rectangle([-100.50, 47.20, -100.47, 47.23]),
    crs: 'EPSG:32614',
    notes: 'Candidato vegetacion: agricultura de grandes parcelas'
  },
  vegetation_louisiana_wetland: {
    label: 'Louisiana coastal wetland',
    aoi: ee.Geometry.Rectangle([-90.20, 29.50, -90.17, 29.53]),
    crs: 'EPSG:32615',
    notes: 'Candidato vegetacion: humedal costero'
  },
  vegetation_oregon_forest: {
    label: 'Oregon Coast Range forest',
    aoi: ee.Geometry.Rectangle([-123.35, 44.30, -123.32, 44.33]),
    crs: 'EPSG:32610',
    notes: 'Candidato vegetacion: bosque humedo'
  },
  vegetation_central_valley_orchard: {
    label: 'Central Valley orchards',
    aoi: ee.Geometry.Rectangle([-120.98, 37.67, -120.95, 37.70]),
    crs: 'EPSG:32610',
    notes: 'Candidato vegetacion: huertos/agricultura'
  },
  urban_san_francisco_ca: {
    label: 'San Francisco dense urban',
    aoi: ee.Geometry.Rectangle([-122.42, 37.77, -122.39, 37.80]),
    crs: 'EPSG:32610',
    notes: 'Candidato urbano: ciudad densa + costa'
  },
  urban_boston_ma: {
    label: 'Boston urban core',
    aoi: ee.Geometry.Rectangle([-71.08, 42.35, -71.05, 42.38]),
    crs: 'EPSG:32619',
    notes: 'Candidato urbano: ciudad densa'
  },
  urban_newark_nj: {
    label: 'Newark industrial urban',
    aoi: ee.Geometry.Rectangle([-74.18, 40.72, -74.15, 40.75]),
    crs: 'EPSG:32618',
    notes: 'Candidato urbano: industrial/urbano denso'
  },
  urban_salt_lake_city_ut: {
    label: 'Salt Lake City urban',
    aoi: ee.Geometry.Rectangle([-111.91, 40.75, -111.88, 40.78]),
    crs: 'EPSG:32612',
    notes: 'Candidato urbano: ciudad + arido'
  },
  soil_alvord_desert_or: {
    label: 'Alvord Desert playa',
    aoi: ee.Geometry.Rectangle([-118.54, 42.53, -118.51, 42.56]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: playa/desierto'
  },
  soil_trona_pinnacles_ca: {
    label: 'Trona Pinnacles',
    aoi: ee.Geometry.Rectangle([-117.40, 35.62, -117.37, 35.65]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: terreno desertico'
  },
  soil_sierrita_mine_az: {
    label: 'Sierrita copper mine',
    aoi: ee.Geometry.Rectangle([-111.15, 31.90, -111.12, 31.93]),
    crs: 'EPSG:32612',
    notes: 'Candidato suelo: mina/corte abierto'
  },
  soil_carrizo_plain_ca: {
    label: 'Carrizo Plain dry grassland',
    aoi: ee.Geometry.Rectangle([-119.78, 35.20, -119.75, 35.23]),
    crs: 'EPSG:32611',
    notes: 'Candidato suelo: planicie arida'
  },
  water_colorado_river_az: {
    label: 'Colorado River Arizona',
    aoi: ee.Geometry.Rectangle([-114.60, 34.80, -114.57, 34.83]),
    crs: 'EPSG:32611',
    notes: 'Candidato agua: rio + desierto'
  },
  water_rio_grande_tx: {
    label: 'Rio Grande Laredo',
    aoi: ee.Geometry.Rectangle([-99.52, 27.50, -99.49, 27.53]),
    crs: 'EPSG:32614',
    notes: 'Candidato agua: rio + urbano/agricultura'
  },
  water_lake_pontchartrain_la: {
    label: 'Lake Pontchartrain shore',
    aoi: ee.Geometry.Rectangle([-90.10, 30.10, -90.07, 30.13]),
    crs: 'EPSG:32615',
    notes: 'Candidato agua: lago + humedal/urbano'
  },
  water_outer_banks_nc: {
    label: 'Outer Banks coastline',
    aoi: ee.Geometry.Rectangle([-75.55, 35.88, -75.52, 35.91]),
    crs: 'EPSG:32618',
    notes: 'Candidato agua: oceano + costa'
  },
  soil_st_anthony_dunes_id: {
    label: 'St. Anthony Sand Dunes',
    aoi: ee.Geometry.Rectangle([-111.80, 43.95, -111.77, 43.98]),
    crs: 'EPSG:32612',
    notes: 'Retry suelo: dunas activas, fuera de zona militar'
  },
  soil_great_sand_dunes_co: {
    label: 'Great Sand Dunes',
    aoi: ee.Geometry.Rectangle([-105.56, 37.74, -105.53, 37.77]),
    crs: 'EPSG:32613',
    notes: 'Retry suelo: dunas/barren land'
  },
  soil_coral_pink_dunes_ut: {
    label: 'Coral Pink Sand Dunes',
    aoi: ee.Geometry.Rectangle([-112.74, 37.03, -112.71, 37.06]),
    crs: 'EPSG:32612',
    notes: 'Retry suelo: dunas'
  },
  soil_kennecott_tailings_ut: {
    label: 'Kennecott tailings',
    aoi: ee.Geometry.Rectangle([-112.18, 40.68, -112.15, 40.71]),
    crs: 'EPSG:32612',
    notes: 'Retry suelo: relaves/suelo expuesto'
  }
};

// Lotes de exportacion. Cambia ACTIVE_BATCH para crear tareas por tanda.
// Los lotes previos se conservan para reproducibilidad, pero no hace falta
// reexportarlos si ya existen localmente.
var REGION_GROUPS = {
  core_01: [
    'san_joaquin',
    'phoenix',
    'nola'
  ],
  soil_01: [
    'soil_white_sands_nm',
    'soil_bonneville_ut',
    'soil_imperial_dunes_ca',
    'soil_black_rock_nv',
    'soil_morenci_mine_az'
  ],
  water_01: [
    'water_salton_sea_ca',
    'water_lake_mead_nv',
    'water_great_salt_lake_ut',
    'water_okeechobee_fl',
    'water_lake_erie_oh'
  ],
  expansion_balanced_01: [
    'vegetation_iowa_cropland',
    'vegetation_mississippi_forest',
    'vegetation_willamette_orchard',
    'vegetation_everglades_wetland',
    'urban_los_angeles_ca',
    'urban_chicago_il',
    'urban_houston_tx',
    'urban_manhattan_ny',
    'soil_death_valley_ca',
    'soil_bingham_mine_ut',
    'soil_hibbing_mine_mn',
    'soil_lunar_crater_nv',
    'water_chesapeake_md',
    'water_sacramento_delta_ca',
    'water_columbia_river_wa',
    'water_florida_keys_fl'
  ],
  expansion_balanced_02: [
    'vegetation_nebraska_pivot',
    'vegetation_arkansas_delta_cropland',
    'vegetation_maine_forest',
    'vegetation_california_vineyards',
    'urban_seattle_wa',
    'urban_denver_co',
    'urban_atlanta_ga',
    'urban_miami_fl',
    'soil_mojave_dry_lake_ca',
    'soil_yucca_flat_nv',
    'soil_grants_mine_nm',
    'soil_powder_river_mine_wy',
    'water_mississippi_river_la',
    'water_detroit_river_mi',
    'water_puget_sound_wa',
    'water_lake_tahoe_ca'
  ],
  expansion_balanced_03: [
    'vegetation_kansas_cropland',
    'vegetation_vermont_forest',
    'vegetation_georgia_forest',
    'vegetation_yakima_orchard',
    'urban_philadelphia_pa',
    'urban_dallas_tx',
    'urban_las_vegas_nv',
    'urban_minneapolis_mn',
    'soil_san_rafael_desert_ut',
    'soil_red_desert_wy',
    'soil_yuma_desert_az',
    'soil_soda_lake_ca',
    'water_hudson_river_ny',
    'water_missouri_river_mo',
    'water_lake_michigan_wi',
    'water_cape_cod_ma'
  ],
  expansion_balanced_04: [
    'vegetation_north_dakota_cropland',
    'vegetation_louisiana_wetland',
    'vegetation_oregon_forest',
    'vegetation_central_valley_orchard',
    'urban_san_francisco_ca',
    'urban_boston_ma',
    'urban_newark_nj',
    'urban_salt_lake_city_ut',
    'soil_alvord_desert_or',
    'soil_trona_pinnacles_ca',
    'soil_sierrita_mine_az',
    'soil_carrizo_plain_ca',
    'water_colorado_river_az',
    'water_rio_grande_tx',
    'water_lake_pontchartrain_la',
    'water_outer_banks_nc'
  ],
  soil_retry_01: [
    'soil_st_anthony_dunes_id',
    'soil_great_sand_dunes_co',
    'soil_coral_pink_dunes_ut',
    'soil_kennecott_tailings_ut'
  ]
};

function uniqueKeys(keys) {
  var seen = {};
  var out = [];

  for (var i = 0; i < keys.length; i++) {
    if (!seen[keys[i]]) {
      seen[keys[i]] = true;
      out.push(keys[i]);
    }
  }

  return out;
}

function removeKeys(keys, blockedKeys) {
  var blocked = {};
  var out = [];

  for (var i = 0; i < blockedKeys.length; i++) {
    blocked[blockedKeys[i]] = true;
  }

  for (var j = 0; j < keys.length; j++) {
    if (!blocked[keys[j]]) {
      out.push(keys[j]);
    }
  }

  return out;
}

// Backfill unico para completar data/raw/e0/<region>/nlcd_raw.tif en las
// regiones que ya tienen NAIP + NLCD localmente. Las tres excluidas no tienen
// aun pares completos locales, asi que requeririan otro lote con NAIP/NLCD4.
REGION_GROUPS.raw_backfill_existing = removeKeys(uniqueKeys(
  []
    .concat(REGION_GROUPS.core_01)
    .concat(REGION_GROUPS.soil_01)
    .concat(REGION_GROUPS.water_01)
    .concat(REGION_GROUPS.expansion_balanced_01)
    .concat(REGION_GROUPS.expansion_balanced_02)
    .concat(REGION_GROUPS.expansion_balanced_03)
    .concat(REGION_GROUPS.expansion_balanced_04)
    .concat(REGION_GROUPS.soil_retry_01)
), [
  'soil_mojave_dry_lake_ca',
  'soil_yucca_flat_nv',
  'water_outer_banks_nc'
]);

var ACTIVE_BATCH = 'raw_backfill_existing';
var EXPORT_REGION_KEYS = REGION_GROUPS[ACTIVE_BATCH];

if (!EXPORT_REGION_KEYS) {
  throw new Error('ACTIVE_BATCH no existe: ' + ACTIVE_BATCH);
}

// NLCD -> 4 clases E0:
//   0 vegetation
//   1 soil
//   2 water
//   3 urban
// 255 ignored / no target
var NLCD_FROM = [
  11, 12,
  21, 22, 23, 24,
  31,
  41, 42, 43, 51, 52, 71, 72, 73, 74, 81, 82, 90, 95
];

var NLCD_TO = [
  2, 2,
  3, 3, 3, 3,
  1,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
];

var PALETTE = [
  '228B22', // vegetation
  '8B4513', // soil
  '1E90FF', // water
  '808080'  // urban
];

// ---------------------------------------------------------------------------
// Funciones
// ---------------------------------------------------------------------------

function buildNaip(regionKey, aoi) {
  var collection = ee.ImageCollection('USDA/NAIP/DOQQ')
    .filterBounds(aoi)
    .filterDate('2020-01-01', '2023-12-31');

  print('NAIP count - ' + regionKey, collection.size());

  return collection
    .sort('system:time_start', false)
    .mosaic()
    .select(['R', 'G', 'B', 'N'])
    .clip(aoi)
    .toByte();
}

function buildNlcd4(aoi) {
  var nlcd = ee.Image('USGS/NLCD_RELEASES/2021_REL/NLCD/2021')
    .select('landcover')
    .clip(aoi);

  return nlcd
    .remap(NLCD_FROM, NLCD_TO, 255)
    .rename('class')
    .toByte();
}

function buildNlcdRaw(aoi) {
  return ee.Image('USGS/NLCD_RELEASES/2021_REL/NLCD/2021')
    .select('landcover')
    .rename('nlcd_code')
    .clip(aoi)
    .toByte();
}

function addClassStats(regionKey, aoi, nlcd4) {
  var indicators = nlcd4.eq(0).rename('vegetation')
    .addBands(nlcd4.eq(1).rename('soil'))
    .addBands(nlcd4.eq(2).rename('water'))
    .addBands(nlcd4.eq(3).rename('urban'));

  var stats = indicators.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: aoi,
    scale: 30,
    maxPixels: 1e9
  });

  print('Class proportions - ' + regionKey, stats);
}

function exportRegion(regionKey) {
  var region = REGIONS[regionKey];
  var aoi = region.aoi;

  print('==============================');
  print('Region:', regionKey, region.label);
  print('Notes:', region.notes);
  print('CRS:', region.crs);

  Map.addLayer(aoi, {color: 'red'}, regionKey + ' AOI', false);

  if (EXPORT_NAIP) {
    var naip = buildNaip(regionKey, aoi);
    Map.addLayer(naip, {bands: ['R', 'G', 'B'], min: 0, max: 255}, regionKey + ' NAIP RGB', false);

    Export.image.toDrive({
      image: naip,
      description: 'e0_' + regionKey + '_naip',
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'e0_' + regionKey + '_naip',
      region: aoi,
      scale: 1,
      crs: region.crs,
      maxPixels: 1e13
    });
  }

  if (EXPORT_NLCD4) {
    var nlcd4 = buildNlcd4(aoi);
    addClassStats(regionKey, aoi, nlcd4);
    Map.addLayer(nlcd4, {min: 0, max: 3, palette: PALETTE}, regionKey + ' NLCD 4 classes', false);

    Export.image.toDrive({
      image: nlcd4,
      description: 'e0_' + regionKey + '_nlcd',
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'e0_' + regionKey + '_nlcd',
      region: aoi,
      scale: 30,
      crs: region.crs,
      maxPixels: 1e13
    });
  }

  if (EXPORT_NLCD_RAW) {
    var nlcdRaw = buildNlcdRaw(aoi);
    Map.addLayer(nlcdRaw, {}, regionKey + ' NLCD raw codes', false);

    Export.image.toDrive({
      image: nlcdRaw,
      description: 'e0_' + regionKey + '_nlcd_raw',
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'e0_' + regionKey + '_nlcd_raw',
      region: aoi,
      scale: 30,
      crs: region.crs,
      maxPixels: 1e13
    });
  }
}

// ---------------------------------------------------------------------------
// Ejecutar
// ---------------------------------------------------------------------------

Map.setCenter(-105, 37, 4);
print('Active batch:', ACTIVE_BATCH);
print('Regions in batch:', EXPORT_REGION_KEYS);

for (var i = 0; i < EXPORT_REGION_KEYS.length; i++) {
  exportRegion(EXPORT_REGION_KEYS[i]);
}

print('Tareas creadas. Ejecuta cada Export en Tasks.');
print('Drive folder:', DRIVE_FOLDER);
