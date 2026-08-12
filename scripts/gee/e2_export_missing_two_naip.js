/*
 * E2 V3 - Reintento final: solo dos NAIP faltantes
 *
 * Faltan localmente:
 *   e0_v3_tree_013_naip.tif
 *   e0_v3_low_vegetation_013_naip.tif
 *
 * En GEE:
 *   1. Click Run.
 *   2. En Tasks/Tareas, ejecutar las 2 tareas.
 *   3. Descargar desde Drive cuando terminen.
 */

var DRIVE_FOLDER = "HACK_E2_EXPANSION_V3_MISSING_TWO_NAIP";

var REGIONS = {
  v3_tree_013: {
    aoi: ee.Geometry.Rectangle([-116.99929, 38.61461, -116.99029, 38.62361]),
    crs: "EPSG:32611"
  },
  v3_low_vegetation_013: {
    aoi: ee.Geometry.Rectangle([-117.51133, 42.81473, -117.50233, 42.82373]),
    crs: "EPSG:32611"
  }
};

var REGION_KEYS = [
  "v3_tree_013",
  "v3_low_vegetation_013"
];

function buildNaip(aoi) {
  return ee.ImageCollection("USDA/NAIP/DOQQ")
    .filterBounds(aoi)
    .filterDate("2020-01-01", "2023-12-31")
    .sort("system:time_start", false)
    .mosaic()
    .select(["R", "G", "B", "N"])
    .clip(aoi)
    .toByte();
}

function exportNaip(regionKey) {
  var region = REGIONS[regionKey];

  print("Creando NAIP:", regionKey, "->", DRIVE_FOLDER);

  Export.image.toDrive({
    image: buildNaip(region.aoi),
    description: "e0_" + regionKey + "_naip",
    folder: DRIVE_FOLDER,
    fileNamePrefix: "e0_" + regionKey + "_naip",
    region: region.aoi,
    scale: 1,
    crs: region.crs,
    maxPixels: 1e13
  });
}

Map.setCenter(-117, 40, 5);
print("Drive folder:", DRIVE_FOLDER);
print("Regions:", REGION_KEYS);

for (var i = 0; i < REGION_KEYS.length; i++) {
  exportNaip(REGION_KEYS[i]);
}

print("Listo: ejecuta manualmente las 2 tareas en Tasks/Tareas.");
