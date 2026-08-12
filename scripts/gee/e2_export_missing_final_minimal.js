/*
 * E2 V3 - Reintento minimo solo regiones faltantes 013/014
 *
 * Uso en Google Earth Engine:
 *   1. Pegar este archivo en https://code.earthengine.google.com/
 *   2. Click Run.
 *   3. Abrir la pestana Tasks/Tareas.
 *   4. Ejecutar manualmente las 24 tareas creadas.
 *
 * Drive:
 *   Los archivos aparecen cuando las tareas terminan, no al hacer Run.
 */

var DRIVE_FOLDER = "HACK_E2_EXPANSION_V3_MISSING_FINAL";

var REGIONS = {
  v3_tree_013: {
    aoi: ee.Geometry.Rectangle([-116.99929, 38.61461, -116.99029, 38.62361]),
    crs: "EPSG:32611"
  },
  v3_low_vegetation_013: {
    aoi: ee.Geometry.Rectangle([-117.51133, 42.81473, -117.50233, 42.82373]),
    crs: "EPSG:32611"
  },
  v3_crop_013: {
    aoi: ee.Geometry.Rectangle([-102.34834, 36.73738, -102.33934, 36.74638]),
    crs: "EPSG:32613"
  },
  v3_barren_013: {
    aoi: ee.Geometry.Rectangle([-113.57017, 41.29519, -113.56117, 41.30419]),
    crs: "EPSG:32612"
  },
  v3_water_013: {
    aoi: ee.Geometry.Rectangle([-124.07241, 46.92828, -124.06341, 46.93728]),
    crs: "EPSG:32610"
  },
  v3_urban_013: {
    aoi: ee.Geometry.Rectangle([-80.70189, 28.35408, -80.69289, 28.36308]),
    crs: "EPSG:32617"
  },
  v3_tree_014: {
    aoi: ee.Geometry.Rectangle([-78.62750, 41.50194, -78.61850, 41.51094]),
    crs: "EPSG:32617"
  },
  v3_low_vegetation_014: {
    aoi: ee.Geometry.Rectangle([-117.37462, 36.08889, -117.36562, 36.09789]),
    crs: "EPSG:32611"
  },
  v3_crop_014: {
    aoi: ee.Geometry.Rectangle([-97.53514, 26.10535, -97.52614, 26.11435]),
    crs: "EPSG:32614"
  },
  v3_barren_014: {
    aoi: ee.Geometry.Rectangle([-114.28248, 32.41547, -114.27348, 32.42447]),
    crs: "EPSG:32611"
  },
  v3_water_014: {
    aoi: ee.Geometry.Rectangle([-94.77929, 29.55914, -94.77029, 29.56814]),
    crs: "EPSG:32615"
  },
  v3_urban_014: {
    aoi: ee.Geometry.Rectangle([-106.61929, 35.07199, -106.61029, 35.08099]),
    crs: "EPSG:32613"
  }
};

var REGION_KEYS = [
  "v3_tree_013",
  "v3_low_vegetation_013",
  "v3_crop_013",
  "v3_barren_013",
  "v3_water_013",
  "v3_urban_013",
  "v3_tree_014",
  "v3_low_vegetation_014",
  "v3_crop_014",
  "v3_barren_014",
  "v3_water_014",
  "v3_urban_014"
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

function buildNlcdRaw(aoi) {
  return ee.Image("USGS/NLCD_RELEASES/2021_REL/NLCD/2021")
    .select("landcover")
    .rename("nlcd_code")
    .clip(aoi)
    .toByte();
}

function exportRegion(regionKey) {
  var region = REGIONS[regionKey];
  var aoi = region.aoi;

  print("Creando tareas:", regionKey, "->", DRIVE_FOLDER);

  Export.image.toDrive({
    image: buildNaip(aoi),
    description: "e0_" + regionKey + "_naip",
    folder: DRIVE_FOLDER,
    fileNamePrefix: "e0_" + regionKey + "_naip",
    region: aoi,
    scale: 1,
    crs: region.crs,
    maxPixels: 1e13
  });

  Export.image.toDrive({
    image: buildNlcdRaw(aoi),
    description: "e0_" + regionKey + "_nlcd_raw",
    folder: DRIVE_FOLDER,
    fileNamePrefix: "e0_" + regionKey + "_nlcd_raw",
    region: aoi,
    scale: 30,
    crs: region.crs,
    maxPixels: 1e13
  });
}

Map.setCenter(-98, 39, 4);
print("Drive folder:", DRIVE_FOLDER);
print("Regions:", REGION_KEYS);

for (var i = 0; i < REGION_KEYS.length; i++) {
  exportRegion(REGION_KEYS[i]);
}

print("Listo: ahora ve a Tasks/Tareas y ejecuta manualmente las 24 tareas.");
