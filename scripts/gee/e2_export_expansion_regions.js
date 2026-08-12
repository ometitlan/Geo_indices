/*
 * E2 - Exportar expansion NAIP + NLCD raw desde catalogo JSON
 * ===========================================================
 *
 * Generado por:
 *   python scripts/e2/generate_gee_e2_expansion_export.py
 *
 * Fuente:
 *   configs/e2/e2_expansion_regions_v2.json
 *
 * Uso:
 *   1. Abrir https://code.earthengine.google.com/
 *   2. Pegar este archivo.
 *   3. Cambiar ACTIVE_BATCH si hace falta.
 *   4. Ejecutar Run.
 *   5. En Tasks, ejecutar exportaciones.
 *   6. Organizar localmente con:
 *        python scripts/e0/organize_gee_e0_exports.py --source <carpeta_descargas>
 *
 * Salida por region:
 *   e0_<region>_naip.tif
 *   e0_<region>_nlcd_raw.tif
 *   e0_<region>_nlcd.tif       opcional, vista rapida 4-clases
 */

var DRIVE_FOLDER = "HACK_E2_EXPANSION_RAW";

// Para E2, NAIP + NLCD raw es suficiente. NLCD4 solo se exporta si quieres
// una capa rapida de inspeccion compatible con los pilotos E0/E1.
var EXPORT_NAIP = true;
var EXPORT_NLCD4 = false;
var EXPORT_NLCD_RAW = true;

var REGIONS = {
  tree_appalachian_pa: {
    label: "tree_appalachian_pa",
    aoi: ee.Geometry.Rectangle([-78.10000, 41.20000, -78.07000, 41.23000]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "appalachian_mixed_deciduous",
    priority: 1,
    notes: "Bosque mixto del noreste; textura y fenologia distinta a bosques del oeste."
  },
  tree_ozark_mo: {
    label: "tree_ozark_mo",
    aoi: ee.Geometry.Rectangle([-91.27000, 37.15000, -91.24000, 37.18000]),
    crs: "EPSG:32615",
    targetClass: "tree",
    visualSubtype: "ozark_hardwood_forest",
    priority: 1,
    notes: "Bosque templado interior con relieve; contraste contra low vegetation y agua pequena."
  },
  tree_olympic_wa: {
    label: "tree_olympic_wa",
    aoi: ee.Geometry.Rectangle([-123.75000, 47.78000, -123.72000, 47.81000]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "pacific_northwest_conifer",
    priority: 1,
    notes: "Coniferas humedas del noroeste; textura densa y oscura."
  },
  tree_rocky_mountain_co: {
    label: "tree_rocky_mountain_co",
    aoi: ee.Geometry.Rectangle([-105.65000, 39.59000, -105.62000, 39.62000]),
    crs: "EPSG:32613",
    targetClass: "tree",
    visualSubtype: "montane_conifer",
    priority: 1,
    notes: "Bosque montano con claros y sombras; hard negative con barren rocoso."
  },
  tree_pine_barrens_nj: {
    label: "tree_pine_barrens_nj",
    aoi: ee.Geometry.Rectangle([-74.62000, 39.80000, -74.59000, 39.83000]),
    crs: "EPSG:32618",
    targetClass: "tree",
    visualSubtype: "pine_barrens",
    priority: 1,
    notes: "Pino bajo/arena; visualmente cercano a low vegetation y suelo claro."
  },
  tree_adirondack_ny: {
    label: "tree_adirondack_ny",
    aoi: ee.Geometry.Rectangle([-74.16000, 44.08000, -74.13000, 44.11000]),
    crs: "EPSG:32618",
    targetClass: "tree",
    visualSubtype: "northeast_mixed_forest",
    priority: 1,
    notes: "Bosque del noreste frio; distinta apariencia a Appalachia y costa oeste."
  },
  tree_sierra_nevada_ca: {
    label: "tree_sierra_nevada_ca",
    aoi: ee.Geometry.Rectangle([-120.00000, 38.78000, -119.97000, 38.81000]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "sierra_conifer",
    priority: 1,
    notes: "Coniferas secas de Sierra Nevada; mezcla con roca y claros."
  },
  tree_upper_peninsula_mi: {
    label: "tree_upper_peninsula_mi",
    aoi: ee.Geometry.Rectangle([-88.65000, 46.43000, -88.62000, 46.46000]),
    crs: "EPSG:32616",
    targetClass: "tree",
    visualSubtype: "great_lakes_mixed_forest",
    priority: 1,
    notes: "Bosque mixto cerca de los Grandes Lagos; humedad y textura distintas."
  },
  lowveg_texas_hill_country: {
    label: "lowveg_texas_hill_country",
    aoi: ee.Geometry.Rectangle([-99.40000, 30.25000, -99.37000, 30.28000]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "dry_grass_shrub_mosaic",
    priority: 1,
    notes: "Pastizal y matorral seco de Texas; hard negative con barren claro."
  },
  lowveg_sagebrush_id: {
    label: "lowveg_sagebrush_id",
    aoi: ee.Geometry.Rectangle([-114.05000, 43.02000, -114.02000, 43.05000]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "sagebrush_steppe",
    priority: 1,
    notes: "Sagebrush/steppe; separa vegetacion rala de suelo desnudo."
  },
  lowveg_great_basin_nv: {
    label: "lowveg_great_basin_nv",
    aoi: ee.Geometry.Rectangle([-116.70000, 39.10000, -116.67000, 39.13000]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "great_basin_shrubland",
    priority: 1,
    notes: "Matorral arido de Nevada; confusion esperada con barren."
  },
  lowveg_oklahoma_prairie: {
    label: "lowveg_oklahoma_prairie",
    aoi: ee.Geometry.Rectangle([-97.35000, 36.35000, -97.32000, 36.38000]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "southern_prairie",
    priority: 1,
    notes: "Pradera del sur; color y textura distintos a pastizal del norte."
  },
  lowveg_montana_grassland: {
    label: "lowveg_montana_grassland",
    aoi: ee.Geometry.Rectangle([-109.70000, 46.85000, -109.67000, 46.88000]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "northern_grassland",
    priority: 1,
    notes: "Pastizal de Montana; parcelas grandes y vegetacion baja."
  },
  lowveg_california_chaparral: {
    label: "lowveg_california_chaparral",
    aoi: ee.Geometry.Rectangle([-117.12000, 34.25000, -117.09000, 34.28000]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "chaparral",
    priority: 1,
    notes: "Chaparral mediterraneo; textura rugosa y sombras."
  },
  lowveg_new_mexico_shrubland: {
    label: "lowveg_new_mexico_shrubland",
    aoi: ee.Geometry.Rectangle([-106.90000, 34.45000, -106.87000, 34.48000]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "desert_shrubland",
    priority: 1,
    notes: "Matorral desertico de Nuevo Mexico; hard negative con barren natural."
  },
  lowveg_florida_marsh_edge: {
    label: "lowveg_florida_marsh_edge",
    aoi: ee.Geometry.Rectangle([-81.05000, 28.05000, -81.02000, 28.08000]),
    crs: "EPSG:32617",
    targetClass: "low_vegetation",
    visualSubtype: "wetland_herbaceous",
    priority: 1,
    notes: "Vegetacion herbacea humeda; separa low vegetation de water."
  },
  crop_illinois_corn_soy: {
    label: "crop_illinois_corn_soy",
    aoi: ee.Geometry.Rectangle([-88.70000, 40.25000, -88.67000, 40.28000]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "midwest_row_crop",
    priority: 1,
    notes: "Maiz/soya del Midwest; patron regular de parcelas."
  },
  crop_minnesota_cropland: {
    label: "crop_minnesota_cropland",
    aoi: ee.Geometry.Rectangle([-94.50000, 44.30000, -94.47000, 44.33000]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "northern_row_crop",
    priority: 1,
    notes: "Cultivo del norte; distinto color/fenologia a Iowa y Kansas."
  },
  crop_texas_panhandle_irrigated: {
    label: "crop_texas_panhandle_irrigated",
    aoi: ee.Geometry.Rectangle([-101.90000, 35.30000, -101.87000, 35.33000]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "semiarid_irrigated_fields",
    priority: 1,
    notes: "Agricultura irrigada semiarida; bordes contra suelo desnudo."
  },
  crop_washington_columbia_basin: {
    label: "crop_washington_columbia_basin",
    aoi: ee.Geometry.Rectangle([-119.25000, 46.80000, -119.22000, 46.83000]),
    crs: "EPSG:32611",
    targetClass: "crop",
    visualSubtype: "irrigated_columbia_basin",
    priority: 1,
    notes: "Agricultura irrigada en zona arida; contraste fuerte con shrubland."
  },
  crop_mississippi_delta: {
    label: "crop_mississippi_delta",
    aoi: ee.Geometry.Rectangle([-90.90000, 33.85000, -90.87000, 33.88000]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "delta_row_crop",
    priority: 1,
    notes: "Cultivo de planicie aluvial; humedad/suelo distinto."
  },
  crop_california_rice_sacramento: {
    label: "crop_california_rice_sacramento",
    aoi: ee.Geometry.Rectangle([-121.85000, 39.00000, -121.82000, 39.03000]),
    crs: "EPSG:32610",
    targetClass: "crop",
    visualSubtype: "rice_fields",
    priority: 1,
    notes: "Arroz/campos inundables; hard negative con water y wetland."
  },
  crop_florida_sugarcane: {
    label: "crop_florida_sugarcane",
    aoi: ee.Geometry.Rectangle([-80.70000, 26.65000, -80.67000, 26.68000]),
    crs: "EPSG:32617",
    targetClass: "crop",
    visualSubtype: "sugarcane",
    priority: 1,
    notes: "Cana de azucar de Florida; vegetacion agricola densa y humeda."
  },
  crop_idaho_potato_fields: {
    label: "crop_idaho_potato_fields",
    aoi: ee.Geometry.Rectangle([-112.50000, 43.50000, -112.47000, 43.53000]),
    crs: "EPSG:32612",
    targetClass: "crop",
    visualSubtype: "intermountain_irrigated_crop",
    priority: 1,
    notes: "Campos irrigados de Idaho; patrones y tonos distintos."
  },
  barren_badlands_sd: {
    label: "barren_badlands_sd",
    aoi: ee.Geometry.Rectangle([-102.50000, 43.75000, -102.47000, 43.78000]),
    crs: "EPSG:32613",
    targetClass: "barren",
    visualSubtype: "eroded_badlands",
    priority: 1,
    notes: "Badlands erosionadas; barren natural con textura fuerte."
  },
  barren_petrified_forest_az: {
    label: "barren_petrified_forest_az",
    aoi: ee.Geometry.Rectangle([-109.85000, 35.08000, -109.82000, 35.11000]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "painted_desert_bare_ground",
    priority: 1,
    notes: "Suelo desnudo colorido de Arizona; espectro distinto a salares."
  },
  barren_bentonite_wy: {
    label: "barren_bentonite_wy",
    aoi: ee.Geometry.Rectangle([-107.95000, 44.45000, -107.92000, 44.48000]),
    crs: "EPSG:32613",
    targetClass: "barren",
    visualSubtype: "clay_badlands",
    priority: 1,
    notes: "Arcillas/bentonita; barren claro con textura fina."
  },
  barren_volcanic_cinders_az: {
    label: "barren_volcanic_cinders_az",
    aoi: ee.Geometry.Rectangle([-111.52000, 35.35000, -111.49000, 35.38000]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "dark_volcanic_cinders",
    priority: 1,
    notes: "Ceniza/lava oscura; amplifica barren oscuro."
  },
  barren_lava_beds_ca: {
    label: "barren_lava_beds_ca",
    aoi: ee.Geometry.Rectangle([-121.55000, 41.70000, -121.52000, 41.73000]),
    crs: "EPSG:32610",
    targetClass: "barren",
    visualSubtype: "lava_field",
    priority: 1,
    notes: "Campo volcanico; textura rocosa y sombras pequenas."
  },
  barren_long_island_sand_mine_ny: {
    label: "barren_long_island_sand_mine_ny",
    aoi: ee.Geometry.Rectangle([-72.85000, 40.92000, -72.82000, 40.95000]),
    crs: "EPSG:32618",
    targetClass: "barren",
    visualSubtype: "humid_region_sand_mine",
    priority: 1,
    notes: "Suelo desnudo/mina de arena en region humeda; caso tipo Nueva York."
  },
  barren_texas_quarry: {
    label: "barren_texas_quarry",
    aoi: ee.Geometry.Rectangle([-97.78000, 30.95000, -97.75000, 30.98000]),
    crs: "EPSG:32614",
    targetClass: "barren",
    visualSubtype: "limestone_quarry",
    priority: 1,
    notes: "Cantera/caliza en Texas; hard negative con urbano claro."
  },
  barren_oklahoma_gypsum_hills: {
    label: "barren_oklahoma_gypsum_hills",
    aoi: ee.Geometry.Rectangle([-99.35000, 36.80000, -99.32000, 36.83000]),
    crs: "EPSG:32614",
    targetClass: "barren",
    visualSubtype: "gypsum_exposure",
    priority: 1,
    notes: "Exposiciones claras de yeso/suelo desnudo; barren no desertico clasico."
  },
  water_colorado_reservoir: {
    label: "water_colorado_reservoir",
    aoi: ee.Geometry.Rectangle([-105.82000, 39.62000, -105.79000, 39.65000]),
    crs: "EPSG:32613",
    targetClass: "water",
    visualSubtype: "mountain_reservoir",
    priority: 1,
    notes: "Embalse en montana; agua oscura con sombras."
  },
  water_susquehanna_pa: {
    label: "water_susquehanna_pa",
    aoi: ee.Geometry.Rectangle([-76.90000, 40.43000, -76.87000, 40.46000]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "wide_river",
    priority: 1,
    notes: "Rio ancho en Pennsylvania; agua turbia/riverina."
  },
  water_mississippi_mn: {
    label: "water_mississippi_mn",
    aoi: ee.Geometry.Rectangle([-93.55000, 45.18000, -93.52000, 45.21000]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "river_lake_complex",
    priority: 1,
    notes: "Rio/lago interior; bordes con vegetacion y suburbio."
  },
  water_gulf_marsh_tx: {
    label: "water_gulf_marsh_tx",
    aoi: ee.Geometry.Rectangle([-94.75000, 29.35000, -94.72000, 29.38000]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "coastal_marsh_water",
    priority: 1,
    notes: "Agua costera y marisma; hard negative con herbaceous wetland."
  },
  water_finger_lakes_ny: {
    label: "water_finger_lakes_ny",
    aoi: ee.Geometry.Rectangle([-76.95000, 42.58000, -76.92000, 42.61000]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "clear_inland_lake",
    priority: 1,
    notes: "Lago interior del noreste; agua clara y borde agricola/bosque."
  },
  water_lake_ozarks_mo: {
    label: "water_lake_ozarks_mo",
    aoi: ee.Geometry.Rectangle([-92.70000, 38.15000, -92.67000, 38.18000]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "reservoir_complex_shore",
    priority: 1,
    notes: "Embalse ramificado; muchas costas y mezcla con urbano/bosque."
  },
  water_snake_river_id: {
    label: "water_snake_river_id",
    aoi: ee.Geometry.Rectangle([-114.48000, 42.60000, -114.45000, 42.63000]),
    crs: "EPSG:32611",
    targetClass: "water",
    visualSubtype: "river_irrigated_desert_edge",
    priority: 1,
    notes: "Rio en zona arida; contraste con crop irrigado y suelo."
  },
  urban_portland_or: {
    label: "urban_portland_or",
    aoi: ee.Geometry.Rectangle([-122.70000, 45.51000, -122.67000, 45.54000]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "tree_rich_urban",
    priority: 1,
    notes: "Urbano arbolado del noroeste; mezcla visual con tree."
  },
  urban_pittsburgh_pa: {
    label: "urban_pittsburgh_pa",
    aoi: ee.Geometry.Rectangle([-80.02000, 40.43000, -79.99000, 40.46000]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "hilly_urban",
    priority: 1,
    notes: "Urbano con relieve y rios; textura distinta a ciudades planas."
  },
  urban_st_louis_mo: {
    label: "urban_st_louis_mo",
    aoi: ee.Geometry.Rectangle([-90.22000, 38.62000, -90.19000, 38.65000]),
    crs: "EPSG:32615",
    targetClass: "urban",
    visualSubtype: "midwest_urban_industrial",
    priority: 1,
    notes: "Urbano/industrial con rio; hard negative con barren industrial."
  },
  urban_san_antonio_tx: {
    label: "urban_san_antonio_tx",
    aoi: ee.Geometry.Rectangle([-98.51000, 29.42000, -98.48000, 29.45000]),
    crs: "EPSG:32614",
    targetClass: "urban",
    visualSubtype: "south_texas_suburban",
    priority: 1,
    notes: "Urbano de Texas; techos claros, suelo seco y vegetacion dispersa."
  },
  urban_orlando_fl: {
    label: "urban_orlando_fl",
    aoi: ee.Geometry.Rectangle([-81.39000, 28.52000, -81.36000, 28.55000]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "humid_suburban",
    priority: 1,
    notes: "Suburbio humedo con lagos y arboles; contraste fuerte con urbano arido."
  },
  urban_detroit_mi: {
    label: "urban_detroit_mi",
    aoi: ee.Geometry.Rectangle([-83.12000, 42.35000, -83.09000, 42.38000]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "great_lakes_urban_industrial",
    priority: 1,
    notes: "Urbano industrial del norte; separa urban de barren/agua."
  },
  urban_albuquerque_nm: {
    label: "urban_albuquerque_nm",
    aoi: ee.Geometry.Rectangle([-106.66000, 35.07000, -106.63000, 35.10000]),
    crs: "EPSG:32613",
    targetClass: "urban",
    visualSubtype: "desert_urban",
    priority: 1,
    notes: "Ciudad arida; hard negative con barren y low vegetation."
  },
  urban_kansas_city_mo: {
    label: "urban_kansas_city_mo",
    aoi: ee.Geometry.Rectangle([-94.60000, 39.08000, -94.57000, 39.11000]),
    crs: "EPSG:32615",
    targetClass: "urban",
    visualSubtype: "midwest_suburban",
    priority: 1,
    notes: "Suburbio/urbano del Midwest; otra textura de calles, arboles y techos."
  }
};

var REGION_GROUPS = {
  expansion_v2_01: [
    "tree_appalachian_pa",
    "lowveg_texas_hill_country",
    "crop_illinois_corn_soy",
    "barren_badlands_sd",
    "water_colorado_reservoir",
    "urban_portland_or",
    "tree_ozark_mo",
    "lowveg_sagebrush_id",
    "crop_minnesota_cropland",
    "barren_petrified_forest_az",
    "water_susquehanna_pa",
    "urban_pittsburgh_pa"
  ],
  expansion_v2_02: [
    "tree_olympic_wa",
    "lowveg_great_basin_nv",
    "crop_texas_panhandle_irrigated",
    "barren_bentonite_wy",
    "water_mississippi_mn",
    "urban_st_louis_mo",
    "tree_rocky_mountain_co",
    "lowveg_oklahoma_prairie",
    "crop_washington_columbia_basin",
    "barren_volcanic_cinders_az",
    "water_gulf_marsh_tx",
    "urban_san_antonio_tx"
  ],
  expansion_v2_03: [
    "tree_pine_barrens_nj",
    "lowveg_montana_grassland",
    "crop_mississippi_delta",
    "barren_lava_beds_ca",
    "water_finger_lakes_ny",
    "urban_orlando_fl",
    "tree_adirondack_ny",
    "lowveg_california_chaparral",
    "crop_california_rice_sacramento",
    "barren_long_island_sand_mine_ny",
    "water_lake_ozarks_mo",
    "urban_detroit_mi"
  ],
  expansion_v2_04: [
    "tree_sierra_nevada_ca",
    "lowveg_new_mexico_shrubland",
    "crop_florida_sugarcane",
    "barren_texas_quarry",
    "water_snake_river_id",
    "urban_albuquerque_nm",
    "tree_upper_peninsula_mi",
    "lowveg_florida_marsh_edge",
    "crop_idaho_potato_fields",
    "barren_oklahoma_gypsum_hills",
    "urban_kansas_city_mo"
  ]
};

var ACTIVE_BATCH = "expansion_v2_01";
var EXPORT_REGION_KEYS = REGION_GROUPS[ACTIVE_BATCH];

if (!EXPORT_REGION_KEYS) {
  throw new Error('ACTIVE_BATCH no existe: ' + ACTIVE_BATCH);
}

// NLCD -> 4 clases de inspeccion:
//   0 vegetation
//   1 barren
//   2 water
//   3 urban
// 255 ignored / no target
var NLCD4_FROM = [
  11, 12,
  21, 22, 23, 24,
  31,
  41, 42, 43, 51, 52, 71, 72, 73, 74, 81, 82, 90, 95
];

var NLCD4_TO = [
  2, 2,
  3, 3, 3, 3,
  1,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
];

var NLCD6_FROM = [
  11, 12,
  21, 22, 23, 24,
  31,
  41, 42, 43,
  51, 52, 71, 72, 73, 74, 90, 95,
  81, 82
];

// 0 tree, 1 low_vegetation, 2 crop, 3 barren, 4 water, 5 urban
var NLCD6_TO = [
  4, 4,
  5, 5, 5, 5,
  3,
  0, 0, 0,
  1, 1, 1, 1, 1, 1, 1, 1,
  2, 2
];

var PALETTE4 = [
  '228B22',
  '8B4513',
  '1E90FF',
  '808080'
];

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

function buildNlcdRaw(aoi) {
  return ee.Image('USGS/NLCD_RELEASES/2021_REL/NLCD/2021')
    .select('landcover')
    .rename('nlcd_code')
    .clip(aoi)
    .toByte();
}

function buildNlcd4(aoi) {
  return buildNlcdRaw(aoi)
    .remap(NLCD4_FROM, NLCD4_TO, 255)
    .rename('class')
    .toByte();
}

function buildNlcd6(aoi) {
  return buildNlcdRaw(aoi)
    .remap(NLCD6_FROM, NLCD6_TO, 255)
    .rename('class6')
    .toByte();
}

function addClassStats(regionKey, aoi) {
  var nlcd6 = buildNlcd6(aoi);
  var indicators = nlcd6.eq(0).rename('tree')
    .addBands(nlcd6.eq(1).rename('low_vegetation'))
    .addBands(nlcd6.eq(2).rename('crop'))
    .addBands(nlcd6.eq(3).rename('barren'))
    .addBands(nlcd6.eq(4).rename('water'))
    .addBands(nlcd6.eq(5).rename('urban'));

  var stats = indicators.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: aoi,
    scale: 30,
    maxPixels: 1e9
  });

  var rawStats = buildNlcdRaw(aoi).reduceRegion({
    reducer: ee.Reducer.frequencyHistogram(),
    geometry: aoi,
    scale: 30,
    maxPixels: 1e9
  });

  print('E2 6-class proportions - ' + regionKey, stats);
  print('NLCD raw histogram - ' + regionKey, rawStats);
}

function exportRegion(regionKey) {
  var region = REGIONS[regionKey];
  var aoi = region.aoi;

  print('==============================');
  print('Region:', regionKey, region.label);
  print('Target class:', region.targetClass);
  print('Visual subtype:', region.visualSubtype);
  print('Notes:', region.notes);
  print('CRS:', region.crs);

  Map.addLayer(aoi, {color: 'red'}, regionKey + ' AOI', false);
  addClassStats(regionKey, aoi);

  if (EXPORT_NAIP) {
    var naip = buildNaip(regionKey, aoi);
    Map.addLayer(
      naip,
      {bands: ['R', 'G', 'B'], min: 0, max: 255},
      regionKey + ' NAIP RGB',
      false
    );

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

  if (EXPORT_NLCD4) {
    var nlcd4 = buildNlcd4(aoi);
    Map.addLayer(
      nlcd4,
      {min: 0, max: 3, palette: PALETTE4},
      regionKey + ' NLCD 4 classes',
      false
    );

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
}

Map.setCenter(-98, 39, 4);
print('Active batch:', ACTIVE_BATCH);
print('Regions in batch:', EXPORT_REGION_KEYS);
print('Drive folder:', DRIVE_FOLDER);

for (var i = 0; i < EXPORT_REGION_KEYS.length; i++) {
  exportRegion(EXPORT_REGION_KEYS[i]);
}

print('Tareas creadas. Ejecuta cada Export en Tasks.');
