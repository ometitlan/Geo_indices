/*
 * E2 - Exportar expansion NAIP + NLCD raw desde catalogo JSON
 * ===========================================================
 *
 * Generado por:
 *   python scripts/e2/generate_gee_e2_expansion_export.py
 *
 * Fuente:
 *   configs/e2/e2_expansion_regions_v3_selected.json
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

var DRIVE_FOLDER = "HACK_E2_EXPANSION_V3_RAW";

// Para E2, NAIP + NLCD raw es suficiente. NLCD4 solo se exporta si quieres
// una capa rapida de inspeccion compatible con los pilotos E0/E1.
var EXPORT_NAIP = true;
var EXPORT_NLCD4 = false;
var EXPORT_NLCD_RAW = true;

var REGIONS = {
  v3_tree_001: {
    label: "v3_tree_001",
    aoi: ee.Geometry.Rectangle([-73.07291, 43.27343, -73.06391, 43.28243]),
    crs: "EPSG:32618",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=4; center=(-73.06841,43.27793)."
  },
  v3_tree_002: {
    label: "v3_tree_002",
    aoi: ee.Geometry.Rectangle([-74.50978, 42.02625, -74.50078, 42.03525]),
    crs: "EPSG:32618",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=4; center=(-74.50528,42.03075)."
  },
  v3_tree_003: {
    label: "v3_tree_003",
    aoi: ee.Geometry.Rectangle([-84.63146, 35.05017, -84.62246, 35.05917]),
    crs: "EPSG:32616",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=4; center=(-84.62696,35.05467)."
  },
  v3_tree_004: {
    label: "v3_tree_004",
    aoi: ee.Geometry.Rectangle([-78.99541, 38.82074, -78.98641, 38.82974]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=4; center=(-78.99091,38.82524)."
  },
  v3_tree_005: {
    label: "v3_tree_005",
    aoi: ee.Geometry.Rectangle([-86.12364, 32.69619, -86.11464, 32.70519]),
    crs: "EPSG:32616",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=4; center=(-86.11914,32.70069)."
  },
  v3_tree_006: {
    label: "v3_tree_006",
    aoi: ee.Geometry.Rectangle([-107.58935, 38.13134, -107.58035, 38.14034]),
    crs: "EPSG:32613",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=2; center=(-107.58485,38.13584)."
  },
  v3_tree_007: {
    label: "v3_tree_007",
    aoi: ee.Geometry.Rectangle([-115.97159, 48.00350, -115.96259, 48.01250]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=2; center=(-115.96709,48.00800)."
  },
  v3_tree_008: {
    label: "v3_tree_008",
    aoi: ee.Geometry.Rectangle([-107.66751, 35.20314, -107.65851, 35.21214]),
    crs: "EPSG:32613",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=2; center=(-107.66301,35.20764)."
  },
  v3_tree_009: {
    label: "v3_tree_009",
    aoi: ee.Geometry.Rectangle([-109.89642, 33.84080, -109.88742, 33.84980]),
    crs: "EPSG:32612",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=2; center=(-109.89192,33.84530)."
  },
  v3_tree_010: {
    label: "v3_tree_010",
    aoi: ee.Geometry.Rectangle([-123.99061, 43.65807, -123.98161, 43.66707]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=2; center=(-123.98611,43.66257)."
  },
  v3_tree_011: {
    label: "v3_tree_011",
    aoi: ee.Geometry.Rectangle([-80.20370, 38.28447, -80.19470, 38.29347]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=2; center=(-80.19920,38.28897)."
  },
  v3_tree_012: {
    label: "v3_tree_012",
    aoi: ee.Geometry.Rectangle([-113.84951, 47.47530, -113.84051, 47.48430]),
    crs: "EPSG:32612",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=tree:1.000; naip_count=1; center=(-113.84501,47.47979)."
  },
  v3_tree_013: {
    label: "v3_tree_013",
    aoi: ee.Geometry.Rectangle([-116.99929, 38.61461, -116.99029, 38.62361]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.999; dominant=tree:0.999; naip_count=2; center=(-116.99479,38.61911)."
  },
  v3_tree_014: {
    label: "v3_tree_014",
    aoi: ee.Geometry.Rectangle([-78.62750, 41.50194, -78.61850, 41.51094]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.999; dominant=tree:0.999; naip_count=3; center=(-78.62300,41.50644)."
  },
  v3_tree_015: {
    label: "v3_tree_015",
    aoi: ee.Geometry.Rectangle([-113.53267, 45.20730, -113.52367, 45.21630]),
    crs: "EPSG:32612",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.998; dominant=tree:0.998; naip_count=2; center=(-113.52817,45.21181)."
  },
  v3_tree_016: {
    label: "v3_tree_016",
    aoi: ee.Geometry.Rectangle([-115.56882, 48.91771, -115.55982, 48.92671]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.997; dominant=tree:0.997; naip_count=4; center=(-115.56432,48.92221)."
  },
  v3_tree_017: {
    label: "v3_tree_017",
    aoi: ee.Geometry.Rectangle([-116.08397, 45.71959, -116.07497, 45.72859]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.995; dominant=tree:0.995; naip_count=2; center=(-116.07947,45.72408)."
  },
  v3_tree_018: {
    label: "v3_tree_018",
    aoi: ee.Geometry.Rectangle([-81.89728, 37.50704, -81.88828, 37.51604]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.994; dominant=tree:0.994; naip_count=4; center=(-81.89278,37.51154)."
  },
  v3_tree_019: {
    label: "v3_tree_019",
    aoi: ee.Geometry.Rectangle([-117.63523, 48.36740, -117.62623, 48.37640]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.993; dominant=tree:0.993; naip_count=8; center=(-117.63073,48.37189)."
  },
  v3_tree_020: {
    label: "v3_tree_020",
    aoi: ee.Geometry.Rectangle([-107.21895, 44.61809, -107.20995, 44.62709]),
    crs: "EPSG:32613",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.991; dominant=tree:0.991; naip_count=2; center=(-107.21445,44.62259)."
  },
  v3_tree_021: {
    label: "v3_tree_021",
    aoi: ee.Geometry.Rectangle([-106.83670, 37.36869, -106.82770, 37.37769]),
    crs: "EPSG:32613",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.990; dominant=tree:0.990; naip_count=4; center=(-106.83220,37.37319)."
  },
  v3_tree_022: {
    label: "v3_tree_022",
    aoi: ee.Geometry.Rectangle([-82.83373, 38.02051, -82.82473, 38.02951]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.988; dominant=tree:0.988; naip_count=2; center=(-82.82923,38.02501)."
  },
  v3_tree_023: {
    label: "v3_tree_023",
    aoi: ee.Geometry.Rectangle([-114.31782, 46.88276, -114.30882, 46.89176]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.988; dominant=tree:0.988; naip_count=4; center=(-114.31332,46.88726)."
  },
  v3_tree_024: {
    label: "v3_tree_024",
    aoi: ee.Geometry.Rectangle([-79.23767, 38.30439, -79.22867, 38.31339]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.987; dominant=tree:0.987; naip_count=4; center=(-79.23317,38.30889)."
  },
  v3_tree_025: {
    label: "v3_tree_025",
    aoi: ee.Geometry.Rectangle([-110.76571, 46.73548, -110.75671, 46.74448]),
    crs: "EPSG:32612",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.986; dominant=tree:0.986; naip_count=1; center=(-110.76121,46.73998)."
  },
  v3_tree_026: {
    label: "v3_tree_026",
    aoi: ee.Geometry.Rectangle([-71.53805, 43.97572, -71.52905, 43.98472]),
    crs: "EPSG:32619",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.986; dominant=tree:0.986; naip_count=2; center=(-71.53355,43.98022)."
  },
  v3_tree_027: {
    label: "v3_tree_027",
    aoi: ee.Geometry.Rectangle([-104.06044, 44.24052, -104.05144, 44.24952]),
    crs: "EPSG:32613",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.985; dominant=tree:0.985; naip_count=10; center=(-104.05594,44.24502)."
  },
  v3_tree_028: {
    label: "v3_tree_028",
    aoi: ee.Geometry.Rectangle([-122.26023, 43.91944, -122.25123, 43.92844]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.984; dominant=tree:0.984; naip_count=4; center=(-122.25573,43.92394)."
  },
  v3_tree_029: {
    label: "v3_tree_029",
    aoi: ee.Geometry.Rectangle([-71.72581, 44.07691, -71.71681, 44.08591]),
    crs: "EPSG:32619",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.983; dominant=tree:0.983; naip_count=2; center=(-71.72131,44.08141)."
  },
  v3_tree_030: {
    label: "v3_tree_030",
    aoi: ee.Geometry.Rectangle([-107.65549, 37.76582, -107.64649, 37.77482]),
    crs: "EPSG:32613",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.982; dominant=tree:0.982; naip_count=2; center=(-107.65099,37.77032)."
  },
  v3_tree_031: {
    label: "v3_tree_031",
    aoi: ee.Geometry.Rectangle([-122.10108, 46.20426, -122.09208, 46.21326]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.976; dominant=tree:0.976; naip_count=1; center=(-122.09658,46.20876)."
  },
  v3_tree_032: {
    label: "v3_tree_032",
    aoi: ee.Geometry.Rectangle([-82.78307, 35.10888, -82.77407, 35.11788]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.974; dominant=tree:0.974; naip_count=4; center=(-82.77857,35.11338)."
  },
  v3_tree_033: {
    label: "v3_tree_033",
    aoi: ee.Geometry.Rectangle([-95.81539, 35.88312, -95.80639, 35.89212]),
    crs: "EPSG:32615",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.974; dominant=tree:0.974; naip_count=4; center=(-95.81089,35.88762)."
  },
  v3_tree_034: {
    label: "v3_tree_034",
    aoi: ee.Geometry.Rectangle([-96.02851, 35.46604, -96.01951, 35.47504]),
    crs: "EPSG:32614",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.972; dominant=tree:0.972; naip_count=2; center=(-96.02401,35.47054)."
  },
  v3_tree_035: {
    label: "v3_tree_035",
    aoi: ee.Geometry.Rectangle([-81.57181, 36.43493, -81.56281, 36.44393]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.971; dominant=tree:0.971; naip_count=8; center=(-81.56731,36.43943)."
  },
  v3_tree_036: {
    label: "v3_tree_036",
    aoi: ee.Geometry.Rectangle([-112.64605, 37.41152, -112.63705, 37.42052]),
    crs: "EPSG:32612",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.971; dominant=tree:0.971; naip_count=1; center=(-112.64155,37.41602)."
  },
  v3_tree_037: {
    label: "v3_tree_037",
    aoi: ee.Geometry.Rectangle([-78.02157, 41.15635, -78.01257, 41.16535]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.971; dominant=tree:0.971; naip_count=1; center=(-78.01707,41.16084)."
  },
  v3_tree_038: {
    label: "v3_tree_038",
    aoi: ee.Geometry.Rectangle([-94.48342, 35.53587, -94.47442, 35.54487]),
    crs: "EPSG:32615",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.970; dominant=tree:0.970; naip_count=3; center=(-94.47892,35.54037)."
  },
  v3_tree_039: {
    label: "v3_tree_039",
    aoi: ee.Geometry.Rectangle([-120.52939, 38.62503, -120.52039, 38.63403]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.969; dominant=tree:0.969; naip_count=4; center=(-120.52489,38.62953)."
  },
  v3_tree_040: {
    label: "v3_tree_040",
    aoi: ee.Geometry.Rectangle([-94.07900, 34.81404, -94.07000, 34.82304]),
    crs: "EPSG:32615",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.964; dominant=tree:0.964; naip_count=4; center=(-94.07450,34.81854)."
  },
  v3_tree_041: {
    label: "v3_tree_041",
    aoi: ee.Geometry.Rectangle([-124.03161, 42.00923, -124.02261, 42.01823]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.964; dominant=tree:0.964; naip_count=2; center=(-124.02711,42.01373)."
  },
  v3_tree_042: {
    label: "v3_tree_042",
    aoi: ee.Geometry.Rectangle([-74.66373, 42.04394, -74.65473, 42.05294]),
    crs: "EPSG:32618",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.963; dominant=tree:0.963; naip_count=2; center=(-74.65923,42.04844)."
  },
  v3_tree_043: {
    label: "v3_tree_043",
    aoi: ee.Geometry.Rectangle([-120.56957, 44.07895, -120.56057, 44.08795]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.963; dominant=tree:0.963; naip_count=4; center=(-120.56507,44.08345)."
  },
  v3_tree_044: {
    label: "v3_tree_044",
    aoi: ee.Geometry.Rectangle([-115.14210, 46.61632, -115.13310, 46.62532]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.961; dominant=tree:0.961; naip_count=4; center=(-115.13760,46.62082)."
  },
  v3_tree_045: {
    label: "v3_tree_045",
    aoi: ee.Geometry.Rectangle([-121.49918, 44.00894, -121.49018, 44.01794]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.960; dominant=tree:0.960; naip_count=4; center=(-121.49468,44.01344)."
  },
  v3_tree_046: {
    label: "v3_tree_046",
    aoi: ee.Geometry.Rectangle([-121.17393, 42.91377, -121.16493, 42.92277]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.959; dominant=tree:0.959; naip_count=2; center=(-121.16943,42.91827)."
  },
  v3_tree_047: {
    label: "v3_tree_047",
    aoi: ee.Geometry.Rectangle([-111.61294, 39.79394, -111.60394, 39.80294]),
    crs: "EPSG:32612",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.958; dominant=tree:0.958; naip_count=1; center=(-111.60844,39.79844)."
  },
  v3_tree_048: {
    label: "v3_tree_048",
    aoi: ee.Geometry.Rectangle([-72.40957, 41.99059, -72.40057, 41.99959]),
    crs: "EPSG:32618",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.958; dominant=tree:0.958; naip_count=5; center=(-72.40507,41.99509)."
  },
  v3_tree_049: {
    label: "v3_tree_049",
    aoi: ee.Geometry.Rectangle([-108.18648, 34.17996, -108.17748, 34.18896]),
    crs: "EPSG:32612",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.957; dominant=tree:0.957; naip_count=8; center=(-108.18197,34.18446)."
  },
  v3_tree_050: {
    label: "v3_tree_050",
    aoi: ee.Geometry.Rectangle([-84.86190, 34.92654, -84.85290, 34.93554]),
    crs: "EPSG:32616",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.957; dominant=tree:0.957; naip_count=5; center=(-84.85740,34.93104)."
  },
  v3_tree_051: {
    label: "v3_tree_051",
    aoi: ee.Geometry.Rectangle([-72.76250, 44.46099, -72.75350, 44.46999]),
    crs: "EPSG:32618",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.956; dominant=tree:0.956; naip_count=4; center=(-72.75800,44.46549)."
  },
  v3_tree_052: {
    label: "v3_tree_052",
    aoi: ee.Geometry.Rectangle([-81.64692, 37.41009, -81.63792, 37.41909]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.953; dominant=tree:0.953; naip_count=2; center=(-81.64242,37.41459)."
  },
  v3_tree_053: {
    label: "v3_tree_053",
    aoi: ee.Geometry.Rectangle([-95.18488, 34.65239, -95.17588, 34.66139]),
    crs: "EPSG:32615",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.952; dominant=tree:0.952; naip_count=4; center=(-95.18038,34.65689)."
  },
  v3_tree_054: {
    label: "v3_tree_054",
    aoi: ee.Geometry.Rectangle([-68.29785, 45.76794, -68.28885, 45.77694]),
    crs: "EPSG:32619",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.952; dominant=tree:0.952; naip_count=1; center=(-68.29335,45.77244)."
  },
  v3_tree_055: {
    label: "v3_tree_055",
    aoi: ee.Geometry.Rectangle([-110.67300, 46.97834, -110.66400, 46.98734]),
    crs: "EPSG:32612",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.951; dominant=tree:0.951; naip_count=1; center=(-110.66850,46.98284)."
  },
  v3_tree_056: {
    label: "v3_tree_056",
    aoi: ee.Geometry.Rectangle([-121.49617, 48.03490, -121.48717, 48.04390]),
    crs: "EPSG:32610",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.950; dominant=tree:0.950; naip_count=2; center=(-121.49167,48.03940)."
  },
  v3_tree_057: {
    label: "v3_tree_057",
    aoi: ee.Geometry.Rectangle([-117.53046, 39.98185, -117.52146, 39.99085]),
    crs: "EPSG:32611",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.949; dominant=tree:0.949; naip_count=1; center=(-117.52596,39.98635)."
  },
  v3_tree_058: {
    label: "v3_tree_058",
    aoi: ee.Geometry.Rectangle([-77.78011, 41.27157, -77.77111, 41.28057]),
    crs: "EPSG:32618",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.949; dominant=tree:0.949; naip_count=1; center=(-77.77561,41.27607)."
  },
  v3_tree_059: {
    label: "v3_tree_059",
    aoi: ee.Geometry.Rectangle([-78.03843, 39.27829, -78.02943, 39.28729]),
    crs: "EPSG:32617",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.949; dominant=tree:0.949; naip_count=4; center=(-78.03393,39.28279)."
  },
  v3_tree_060: {
    label: "v3_tree_060",
    aoi: ee.Geometry.Rectangle([-91.77926, 38.59489, -91.77026, 38.60389]),
    crs: "EPSG:32615",
    targetClass: "tree",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.946; dominant=tree:0.946; naip_count=2; center=(-91.77476,38.59939)."
  },
  v3_low_vegetation_001: {
    label: "v3_low_vegetation_001",
    aoi: ee.Geometry.Rectangle([-112.06656, 34.86426, -112.05756, 34.87326]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=8; center=(-112.06206,34.86876)."
  },
  v3_low_vegetation_002: {
    label: "v3_low_vegetation_002",
    aoi: ee.Geometry.Rectangle([-110.80995, 36.11659, -110.80095, 36.12559]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=8; center=(-110.80545,36.12109)."
  },
  v3_low_vegetation_003: {
    label: "v3_low_vegetation_003",
    aoi: ee.Geometry.Rectangle([-100.04977, 44.24033, -100.04077, 44.24933]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=8; center=(-100.04527,44.24483)."
  },
  v3_low_vegetation_004: {
    label: "v3_low_vegetation_004",
    aoi: ee.Geometry.Rectangle([-99.63660, 42.06258, -99.62760, 42.07158]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=7; center=(-99.63210,42.06708)."
  },
  v3_low_vegetation_005: {
    label: "v3_low_vegetation_005",
    aoi: ee.Geometry.Rectangle([-103.08721, 43.98757, -103.07821, 43.99657]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=6; center=(-103.08271,43.99207)."
  },
  v3_low_vegetation_006: {
    label: "v3_low_vegetation_006",
    aoi: ee.Geometry.Rectangle([-102.06308, 38.16440, -102.05408, 38.17340]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=6; center=(-102.05858,38.16890)."
  },
  v3_low_vegetation_007: {
    label: "v3_low_vegetation_007",
    aoi: ee.Geometry.Rectangle([-107.20022, 46.36559, -107.19122, 46.37459]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=6; center=(-107.19572,46.37009)."
  },
  v3_low_vegetation_008: {
    label: "v3_low_vegetation_008",
    aoi: ee.Geometry.Rectangle([-103.69987, 35.37467, -103.69087, 35.38367]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=5; center=(-103.69537,35.37917)."
  },
  v3_low_vegetation_009: {
    label: "v3_low_vegetation_009",
    aoi: ee.Geometry.Rectangle([-115.68337, 42.67897, -115.67437, 42.68797]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-115.67887,42.68347)."
  },
  v3_low_vegetation_010: {
    label: "v3_low_vegetation_010",
    aoi: ee.Geometry.Rectangle([-103.72431, 32.86776, -103.71531, 32.87676]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-103.71981,32.87226)."
  },
  v3_low_vegetation_011: {
    label: "v3_low_vegetation_011",
    aoi: ee.Geometry.Rectangle([-104.65787, 31.43160, -104.64887, 31.44060]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-104.65337,31.43610)."
  },
  v3_low_vegetation_012: {
    label: "v3_low_vegetation_012",
    aoi: ee.Geometry.Rectangle([-116.62403, 38.49137, -116.61503, 38.50037]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-116.61953,38.49587)."
  },
  v3_low_vegetation_013: {
    label: "v3_low_vegetation_013",
    aoi: ee.Geometry.Rectangle([-117.51133, 42.81473, -117.50233, 42.82373]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-117.50683,42.81924)."
  },
  v3_low_vegetation_014: {
    label: "v3_low_vegetation_014",
    aoi: ee.Geometry.Rectangle([-117.37462, 36.08889, -117.36562, 36.09789]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-117.37012,36.09339)."
  },
  v3_low_vegetation_015: {
    label: "v3_low_vegetation_015",
    aoi: ee.Geometry.Rectangle([-99.62967, 37.33708, -99.62067, 37.34608]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-99.62517,37.34158)."
  },
  v3_low_vegetation_016: {
    label: "v3_low_vegetation_016",
    aoi: ee.Geometry.Rectangle([-110.53958, 34.81426, -110.53058, 34.82326]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-110.53508,34.81876)."
  },
  v3_low_vegetation_017: {
    label: "v3_low_vegetation_017",
    aoi: ee.Geometry.Rectangle([-99.40250, 27.99896, -99.39350, 28.00796]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-99.39800,28.00346)."
  },
  v3_low_vegetation_018: {
    label: "v3_low_vegetation_018",
    aoi: ee.Geometry.Rectangle([-112.38630, 47.65963, -112.37730, 47.66863]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-112.38180,47.66413)."
  },
  v3_low_vegetation_019: {
    label: "v3_low_vegetation_019",
    aoi: ee.Geometry.Rectangle([-108.49781, 35.02582, -108.48881, 35.03482]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-108.49331,35.03032)."
  },
  v3_low_vegetation_020: {
    label: "v3_low_vegetation_020",
    aoi: ee.Geometry.Rectangle([-101.87848, 30.77683, -101.86948, 30.78583]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-101.87398,30.78133)."
  },
  v3_low_vegetation_021: {
    label: "v3_low_vegetation_021",
    aoi: ee.Geometry.Rectangle([-113.88256, 43.82434, -113.87356, 43.83334]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-113.87806,43.82884)."
  },
  v3_low_vegetation_022: {
    label: "v3_low_vegetation_022",
    aoi: ee.Geometry.Rectangle([-120.00399, 45.09020, -119.99498, 45.09920]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-119.99949,45.09470)."
  },
  v3_low_vegetation_023: {
    label: "v3_low_vegetation_023",
    aoi: ee.Geometry.Rectangle([-109.75047, 35.22877, -109.74147, 35.23777]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-109.74597,35.23327)."
  },
  v3_low_vegetation_024: {
    label: "v3_low_vegetation_024",
    aoi: ee.Geometry.Rectangle([-109.13446, 34.60666, -109.12546, 34.61566]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-109.12996,34.61116)."
  },
  v3_low_vegetation_025: {
    label: "v3_low_vegetation_025",
    aoi: ee.Geometry.Rectangle([-105.06680, 31.16344, -105.05780, 31.17244]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-105.06230,31.16794)."
  },
  v3_low_vegetation_026: {
    label: "v3_low_vegetation_026",
    aoi: ee.Geometry.Rectangle([-103.33487, 45.45930, -103.32587, 45.46830]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-103.33038,45.46380)."
  },
  v3_low_vegetation_027: {
    label: "v3_low_vegetation_027",
    aoi: ee.Geometry.Rectangle([-111.46792, 33.75200, -111.45892, 33.76100]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-111.46342,33.75650)."
  },
  v3_low_vegetation_028: {
    label: "v3_low_vegetation_028",
    aoi: ee.Geometry.Rectangle([-107.13631, 46.94674, -107.12731, 46.95574]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-107.13181,46.95124)."
  },
  v3_low_vegetation_029: {
    label: "v3_low_vegetation_029",
    aoi: ee.Geometry.Rectangle([-106.51128, 34.82516, -106.50228, 34.83416]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-106.50678,34.82966)."
  },
  v3_low_vegetation_030: {
    label: "v3_low_vegetation_030",
    aoi: ee.Geometry.Rectangle([-121.00633, 36.72152, -120.99733, 36.73052]),
    crs: "EPSG:32610",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-121.00183,36.72602)."
  },
  v3_low_vegetation_031: {
    label: "v3_low_vegetation_031",
    aoi: ee.Geometry.Rectangle([-93.90682, 48.24093, -93.89782, 48.24993]),
    crs: "EPSG:32615",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-93.90232,48.24543)."
  },
  v3_low_vegetation_032: {
    label: "v3_low_vegetation_032",
    aoi: ee.Geometry.Rectangle([-113.02804, 34.00149, -113.01904, 34.01049]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-113.02354,34.00598)."
  },
  v3_low_vegetation_033: {
    label: "v3_low_vegetation_033",
    aoi: ee.Geometry.Rectangle([-100.48658, 45.04749, -100.47758, 45.05649]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-100.48208,45.05199)."
  },
  v3_low_vegetation_034: {
    label: "v3_low_vegetation_034",
    aoi: ee.Geometry.Rectangle([-110.49811, 34.79665, -110.48911, 34.80565]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-110.49361,34.80115)."
  },
  v3_low_vegetation_035: {
    label: "v3_low_vegetation_035",
    aoi: ee.Geometry.Rectangle([-115.89216, 43.17881, -115.88316, 43.18781]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-115.88766,43.18331)."
  },
  v3_low_vegetation_036: {
    label: "v3_low_vegetation_036",
    aoi: ee.Geometry.Rectangle([-103.57287, 40.16368, -103.56387, 40.17268]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-103.56838,40.16818)."
  },
  v3_low_vegetation_037: {
    label: "v3_low_vegetation_037",
    aoi: ee.Geometry.Rectangle([-115.06508, 33.95661, -115.05608, 33.96560]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-115.06058,33.96111)."
  },
  v3_low_vegetation_038: {
    label: "v3_low_vegetation_038",
    aoi: ee.Geometry.Rectangle([-106.62579, 34.92408, -106.61679, 34.93308]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-106.62129,34.92858)."
  },
  v3_low_vegetation_039: {
    label: "v3_low_vegetation_039",
    aoi: ee.Geometry.Rectangle([-99.72250, 43.69745, -99.71350, 43.70645]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-99.71800,43.70195)."
  },
  v3_low_vegetation_040: {
    label: "v3_low_vegetation_040",
    aoi: ee.Geometry.Rectangle([-102.54725, 32.18598, -102.53825, 32.19498]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-102.54275,32.19048)."
  },
  v3_low_vegetation_041: {
    label: "v3_low_vegetation_041",
    aoi: ee.Geometry.Rectangle([-107.60280, 34.87001, -107.59380, 34.87901]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-107.59830,34.87451)."
  },
  v3_low_vegetation_042: {
    label: "v3_low_vegetation_042",
    aoi: ee.Geometry.Rectangle([-102.78990, 35.43055, -102.78090, 35.43955]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-102.78540,35.43505)."
  },
  v3_low_vegetation_043: {
    label: "v3_low_vegetation_043",
    aoi: ee.Geometry.Rectangle([-108.61547, 48.23960, -108.60647, 48.24860]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-108.61097,48.24410)."
  },
  v3_low_vegetation_044: {
    label: "v3_low_vegetation_044",
    aoi: ee.Geometry.Rectangle([-111.91518, 44.24238, -111.90618, 44.25138]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=4; center=(-111.91068,44.24688)."
  },
  v3_low_vegetation_045: {
    label: "v3_low_vegetation_045",
    aoi: ee.Geometry.Rectangle([-108.60968, 40.96337, -108.60068, 40.97237]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=3; center=(-108.60518,40.96787)."
  },
  v3_low_vegetation_046: {
    label: "v3_low_vegetation_046",
    aoi: ee.Geometry.Rectangle([-104.69900, 31.26435, -104.69000, 31.27335]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=3; center=(-104.69450,31.26885)."
  },
  v3_low_vegetation_047: {
    label: "v3_low_vegetation_047",
    aoi: ee.Geometry.Rectangle([-108.80758, 36.60978, -108.79858, 36.61878]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=3; center=(-108.80308,36.61428)."
  },
  v3_low_vegetation_048: {
    label: "v3_low_vegetation_048",
    aoi: ee.Geometry.Rectangle([-104.33390, 46.00637, -104.32490, 46.01537]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-104.32940,46.01087)."
  },
  v3_low_vegetation_049: {
    label: "v3_low_vegetation_049",
    aoi: ee.Geometry.Rectangle([-103.93237, 34.37917, -103.92337, 34.38817]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-103.92787,34.38367)."
  },
  v3_low_vegetation_050: {
    label: "v3_low_vegetation_050",
    aoi: ee.Geometry.Rectangle([-116.02465, 34.85158, -116.01565, 34.86058]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-116.02015,34.85608)."
  },
  v3_low_vegetation_051: {
    label: "v3_low_vegetation_051",
    aoi: ee.Geometry.Rectangle([-113.39643, 36.78159, -113.38743, 36.79059]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-113.39193,36.78609)."
  },
  v3_low_vegetation_052: {
    label: "v3_low_vegetation_052",
    aoi: ee.Geometry.Rectangle([-112.90959, 44.20452, -112.90059, 44.21352]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-112.90509,44.20902)."
  },
  v3_low_vegetation_053: {
    label: "v3_low_vegetation_053",
    aoi: ee.Geometry.Rectangle([-106.43264, 33.45918, -106.42364, 33.46818]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-106.42814,33.46368)."
  },
  v3_low_vegetation_054: {
    label: "v3_low_vegetation_054",
    aoi: ee.Geometry.Rectangle([-118.23638, 38.62508, -118.22738, 38.63408]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-118.23188,38.62958)."
  },
  v3_low_vegetation_055: {
    label: "v3_low_vegetation_055",
    aoi: ee.Geometry.Rectangle([-114.39035, 42.38184, -114.38135, 42.39084]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-114.38585,42.38633)."
  },
  v3_low_vegetation_056: {
    label: "v3_low_vegetation_056",
    aoi: ee.Geometry.Rectangle([-108.02982, 32.63484, -108.02082, 32.64384]),
    crs: "EPSG:32612",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-108.02532,32.63934)."
  },
  v3_low_vegetation_057: {
    label: "v3_low_vegetation_057",
    aoi: ee.Geometry.Rectangle([-122.51975, 39.02094, -122.51075, 39.02994]),
    crs: "EPSG:32610",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-122.51525,39.02544)."
  },
  v3_low_vegetation_058: {
    label: "v3_low_vegetation_058",
    aoi: ee.Geometry.Rectangle([-114.19142, 40.10565, -114.18242, 40.11465]),
    crs: "EPSG:32611",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-114.18691,40.11015)."
  },
  v3_low_vegetation_059: {
    label: "v3_low_vegetation_059",
    aoi: ee.Geometry.Rectangle([-98.66040, 27.02081, -98.65140, 27.02981]),
    crs: "EPSG:32614",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-98.65590,27.02531)."
  },
  v3_low_vegetation_060: {
    label: "v3_low_vegetation_060",
    aoi: ee.Geometry.Rectangle([-103.89146, 38.53484, -103.88246, 38.54384]),
    crs: "EPSG:32613",
    targetClass: "low_vegetation",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=low_vegetation:1.000; naip_count=2; center=(-103.88697,38.53934)."
  },
  v3_crop_001: {
    label: "v3_crop_001",
    aoi: ee.Geometry.Rectangle([-110.32079, 47.71829, -110.31179, 47.72729]),
    crs: "EPSG:32612",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=4; center=(-110.31629,47.72279)."
  },
  v3_crop_002: {
    label: "v3_crop_002",
    aoi: ee.Geometry.Rectangle([-100.59811, 36.46306, -100.58911, 36.47206]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=4; center=(-100.59361,36.46756)."
  },
  v3_crop_003: {
    label: "v3_crop_003",
    aoi: ee.Geometry.Rectangle([-94.87508, 41.88336, -94.86608, 41.89236]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=4; center=(-94.87058,41.88786)."
  },
  v3_crop_004: {
    label: "v3_crop_004",
    aoi: ee.Geometry.Rectangle([-94.40987, 44.37467, -94.40087, 44.38367]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=4; center=(-94.40537,44.37916)."
  },
  v3_crop_005: {
    label: "v3_crop_005",
    aoi: ee.Geometry.Rectangle([-91.76342, 31.74371, -91.75442, 31.75271]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=4; center=(-91.75893,31.74821)."
  },
  v3_crop_006: {
    label: "v3_crop_006",
    aoi: ee.Geometry.Rectangle([-91.68879, 42.21717, -91.67979, 42.22617]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=4; center=(-91.68429,42.22167)."
  },
  v3_crop_007: {
    label: "v3_crop_007",
    aoi: ee.Geometry.Rectangle([-112.74102, 42.03400, -112.73202, 42.04300]),
    crs: "EPSG:32612",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-112.73652,42.03850)."
  },
  v3_crop_008: {
    label: "v3_crop_008",
    aoi: ee.Geometry.Rectangle([-104.15528, 40.02732, -104.14628, 40.03632]),
    crs: "EPSG:32613",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-104.15078,40.03182)."
  },
  v3_crop_009: {
    label: "v3_crop_009",
    aoi: ee.Geometry.Rectangle([-96.59920, 40.91480, -96.59020, 40.92380]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-96.59470,40.91930)."
  },
  v3_crop_010: {
    label: "v3_crop_010",
    aoi: ee.Geometry.Rectangle([-100.71934, 38.44611, -100.71034, 38.45511]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-100.71484,38.45061)."
  },
  v3_crop_011: {
    label: "v3_crop_011",
    aoi: ee.Geometry.Rectangle([-94.14535, 44.52071, -94.13635, 44.52971]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-94.14085,44.52521)."
  },
  v3_crop_012: {
    label: "v3_crop_012",
    aoi: ee.Geometry.Rectangle([-94.52939, 35.33380, -94.52039, 35.34280]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-94.52489,35.33830)."
  },
  v3_crop_013: {
    label: "v3_crop_013",
    aoi: ee.Geometry.Rectangle([-102.34834, 36.73738, -102.33934, 36.74638]),
    crs: "EPSG:32613",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-102.34384,36.74188)."
  },
  v3_crop_014: {
    label: "v3_crop_014",
    aoi: ee.Geometry.Rectangle([-97.53514, 26.10535, -97.52614, 26.11435]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-97.53064,26.10985)."
  },
  v3_crop_015: {
    label: "v3_crop_015",
    aoi: ee.Geometry.Rectangle([-91.21138, 35.89845, -91.20238, 35.90745]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-91.20688,35.90295)."
  },
  v3_crop_016: {
    label: "v3_crop_016",
    aoi: ee.Geometry.Rectangle([-89.15679, 41.21204, -89.14779, 41.22104]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=2; center=(-89.15229,41.21654)."
  },
  v3_crop_017: {
    label: "v3_crop_017",
    aoi: ee.Geometry.Rectangle([-94.77595, 40.87249, -94.76695, 40.88149]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=crop:1.000; naip_count=4; center=(-94.77145,40.87699)."
  },
  v3_crop_018: {
    label: "v3_crop_018",
    aoi: ee.Geometry.Rectangle([-93.48168, 42.13970, -93.47268, 42.14869]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.999; dominant=crop:0.999; naip_count=2; center=(-93.47719,42.14420)."
  },
  v3_crop_019: {
    label: "v3_crop_019",
    aoi: ee.Geometry.Rectangle([-119.91773, 35.97602, -119.90873, 35.98502]),
    crs: "EPSG:32611",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.998; dominant=crop:0.998; naip_count=2; center=(-119.91323,35.98052)."
  },
  v3_crop_020: {
    label: "v3_crop_020",
    aoi: ee.Geometry.Rectangle([-97.23431, 40.94562, -97.22531, 40.95462]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.987; dominant=crop:0.987; naip_count=2; center=(-97.22981,40.95012)."
  },
  v3_crop_021: {
    label: "v3_crop_021",
    aoi: ee.Geometry.Rectangle([-84.24022, 40.86192, -84.23122, 40.87092]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.984; dominant=crop:0.984; naip_count=2; center=(-84.23572,40.86642)."
  },
  v3_crop_022: {
    label: "v3_crop_022",
    aoi: ee.Geometry.Rectangle([-110.12549, 48.43436, -110.11649, 48.44336]),
    crs: "EPSG:32612",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.983; dominant=crop:0.983; naip_count=8; center=(-110.12099,48.43886)."
  },
  v3_crop_023: {
    label: "v3_crop_023",
    aoi: ee.Geometry.Rectangle([-94.54232, 45.21866, -94.53332, 45.22766]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.977; dominant=crop:0.977; naip_count=2; center=(-94.53782,45.22316)."
  },
  v3_crop_024: {
    label: "v3_crop_024",
    aoi: ee.Geometry.Rectangle([-90.12109, 41.28587, -90.11209, 41.29487]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.976; dominant=crop:0.976; naip_count=4; center=(-90.11659,41.29037)."
  },
  v3_crop_025: {
    label: "v3_crop_025",
    aoi: ee.Geometry.Rectangle([-96.20771, 41.90101, -96.19871, 41.91001]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.970; dominant=crop:0.970; naip_count=2; center=(-96.20321,41.90551)."
  },
  v3_crop_026: {
    label: "v3_crop_026",
    aoi: ee.Geometry.Rectangle([-95.40425, 45.01734, -95.39525, 45.02634]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.970; dominant=crop:0.970; naip_count=2; center=(-95.39975,45.02184)."
  },
  v3_crop_027: {
    label: "v3_crop_027",
    aoi: ee.Geometry.Rectangle([-96.48782, 47.52730, -96.47882, 47.53630]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.970; dominant=crop:0.970; naip_count=2; center=(-96.48332,47.53180)."
  },
  v3_crop_028: {
    label: "v3_crop_028",
    aoi: ee.Geometry.Rectangle([-89.25999, 42.71941, -89.25099, 42.72841]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.970; dominant=crop:0.970; naip_count=4; center=(-89.25549,42.72391)."
  },
  v3_crop_029: {
    label: "v3_crop_029",
    aoi: ee.Geometry.Rectangle([-99.66788, 37.71687, -99.65888, 37.72587]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.969; dominant=crop:0.969; naip_count=2; center=(-99.66338,37.72137)."
  },
  v3_crop_030: {
    label: "v3_crop_030",
    aoi: ee.Geometry.Rectangle([-112.34421, 43.80895, -112.33521, 43.81795]),
    crs: "EPSG:32612",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.969; dominant=crop:0.969; naip_count=4; center=(-112.33971,43.81345)."
  },
  v3_crop_031: {
    label: "v3_crop_031",
    aoi: ee.Geometry.Rectangle([-99.05073, 37.60851, -99.04173, 37.61751]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.969; dominant=crop:0.969; naip_count=2; center=(-99.04623,37.61301)."
  },
  v3_crop_032: {
    label: "v3_crop_032",
    aoi: ee.Geometry.Rectangle([-97.36690, 41.17016, -97.35790, 41.17916]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.969; dominant=crop:0.969; naip_count=2; center=(-97.36240,41.17466)."
  },
  v3_crop_033: {
    label: "v3_crop_033",
    aoi: ee.Geometry.Rectangle([-94.76732, 42.97486, -94.75832, 42.98386]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.969; dominant=crop:0.969; naip_count=2; center=(-94.76282,42.97936)."
  },
  v3_crop_034: {
    label: "v3_crop_034",
    aoi: ee.Geometry.Rectangle([-98.57847, 45.94499, -98.56947, 45.95399]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.968; dominant=crop:0.968; naip_count=7; center=(-98.57397,45.94949)."
  },
  v3_crop_035: {
    label: "v3_crop_035",
    aoi: ee.Geometry.Rectangle([-96.24708, 42.85884, -96.23808, 42.86784]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.964; dominant=crop:0.964; naip_count=4; center=(-96.24258,42.86334)."
  },
  v3_crop_036: {
    label: "v3_crop_036",
    aoi: ee.Geometry.Rectangle([-98.11774, 48.79121, -98.10874, 48.80021]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.964; dominant=crop:0.964; naip_count=4; center=(-98.11324,48.79571)."
  },
  v3_crop_037: {
    label: "v3_crop_037",
    aoi: ee.Geometry.Rectangle([-117.82646, 47.75705, -117.81746, 47.76605]),
    crs: "EPSG:32611",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.963; dominant=crop:0.963; naip_count=2; center=(-117.82196,47.76155)."
  },
  v3_crop_038: {
    label: "v3_crop_038",
    aoi: ee.Geometry.Rectangle([-91.70018, 42.40608, -91.69118, 42.41508]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.962; dominant=crop:0.962; naip_count=4; center=(-91.69568,42.41058)."
  },
  v3_crop_039: {
    label: "v3_crop_039",
    aoi: ee.Geometry.Rectangle([-95.75525, 48.11598, -95.74625, 48.12498]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.962; dominant=crop:0.962; naip_count=8; center=(-95.75075,48.12048)."
  },
  v3_crop_040: {
    label: "v3_crop_040",
    aoi: ee.Geometry.Rectangle([-88.09838, 40.16145, -88.08938, 40.17045]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.962; dominant=crop:0.962; naip_count=2; center=(-88.09388,40.16595)."
  },
  v3_crop_041: {
    label: "v3_crop_041",
    aoi: ee.Geometry.Rectangle([-91.22213, 42.29264, -91.21313, 42.30164]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.961; dominant=crop:0.961; naip_count=2; center=(-91.21763,42.29714)."
  },
  v3_crop_042: {
    label: "v3_crop_042",
    aoi: ee.Geometry.Rectangle([-119.14737, 47.76899, -119.13837, 47.77799]),
    crs: "EPSG:32611",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.961; dominant=crop:0.961; naip_count=2; center=(-119.14287,47.77349)."
  },
  v3_crop_043: {
    label: "v3_crop_043",
    aoi: ee.Geometry.Rectangle([-118.70547, 45.78682, -118.69647, 45.79582]),
    crs: "EPSG:32611",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.959; dominant=crop:0.959; naip_count=2; center=(-118.70097,45.79132)."
  },
  v3_crop_044: {
    label: "v3_crop_044",
    aoi: ee.Geometry.Rectangle([-93.81858, 42.58704, -93.80958, 42.59604]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.958; dominant=crop:0.958; naip_count=4; center=(-93.81408,42.59154)."
  },
  v3_crop_045: {
    label: "v3_crop_045",
    aoi: ee.Geometry.Rectangle([-98.59222, 43.44691, -98.58322, 43.45591]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.957; dominant=crop:0.957; naip_count=4; center=(-98.58772,43.45141)."
  },
  v3_crop_046: {
    label: "v3_crop_046",
    aoi: ee.Geometry.Rectangle([-88.07882, 38.08194, -88.06982, 38.09094]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.956; dominant=crop:0.956; naip_count=2; center=(-88.07432,38.08644)."
  },
  v3_crop_047: {
    label: "v3_crop_047",
    aoi: ee.Geometry.Rectangle([-89.47096, 36.86651, -89.46196, 36.87551]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.956; dominant=crop:0.956; naip_count=4; center=(-89.46646,36.87101)."
  },
  v3_crop_048: {
    label: "v3_crop_048",
    aoi: ee.Geometry.Rectangle([-120.53315, 35.00053, -120.52415, 35.00953]),
    crs: "EPSG:32610",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.952; dominant=crop:0.952; naip_count=4; center=(-120.52865,35.00503)."
  },
  v3_crop_049: {
    label: "v3_crop_049",
    aoi: ee.Geometry.Rectangle([-95.29665, 42.53744, -95.28765, 42.54644]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.952; dominant=crop:0.952; naip_count=2; center=(-95.29215,42.54194)."
  },
  v3_crop_050: {
    label: "v3_crop_050",
    aoi: ee.Geometry.Rectangle([-89.33102, 40.43737, -89.32202, 40.44637]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.951; dominant=crop:0.951; naip_count=4; center=(-89.32652,40.44187)."
  },
  v3_crop_051: {
    label: "v3_crop_051",
    aoi: ee.Geometry.Rectangle([-95.35152, 42.56510, -95.34252, 42.57410]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.951; dominant=crop:0.951; naip_count=4; center=(-95.34702,42.56960)."
  },
  v3_crop_052: {
    label: "v3_crop_052",
    aoi: ee.Geometry.Rectangle([-92.14844, 40.34552, -92.13944, 40.35452]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.948; dominant=crop:0.948; naip_count=2; center=(-92.14394,40.35002)."
  },
  v3_crop_053: {
    label: "v3_crop_053",
    aoi: ee.Geometry.Rectangle([-119.66702, 36.49395, -119.65802, 36.50295]),
    crs: "EPSG:32611",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.947; dominant=crop:0.947; naip_count=4; center=(-119.66252,36.49845)."
  },
  v3_crop_054: {
    label: "v3_crop_054",
    aoi: ee.Geometry.Rectangle([-88.52041, 33.35100, -88.51141, 33.36000]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.947; dominant=crop:0.947; naip_count=3; center=(-88.51591,33.35550)."
  },
  v3_crop_055: {
    label: "v3_crop_055",
    aoi: ee.Geometry.Rectangle([-95.96935, 40.09262, -95.96036, 40.10162]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.946; dominant=crop:0.946; naip_count=2; center=(-95.96486,40.09712)."
  },
  v3_crop_056: {
    label: "v3_crop_056",
    aoi: ee.Geometry.Rectangle([-100.25023, 47.89469, -100.24123, 47.90369]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.945; dominant=crop:0.945; naip_count=8; center=(-100.24573,47.89919)."
  },
  v3_crop_057: {
    label: "v3_crop_057",
    aoi: ee.Geometry.Rectangle([-91.46903, 34.58734, -91.46003, 34.59634]),
    crs: "EPSG:32615",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.945; dominant=crop:0.945; naip_count=2; center=(-91.46453,34.59184)."
  },
  v3_crop_058: {
    label: "v3_crop_058",
    aoi: ee.Geometry.Rectangle([-120.46124, 36.90500, -120.45224, 36.91400]),
    crs: "EPSG:32610",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.943; dominant=crop:0.943; naip_count=2; center=(-120.45674,36.90950)."
  },
  v3_crop_059: {
    label: "v3_crop_059",
    aoi: ee.Geometry.Rectangle([-85.17594, 38.28315, -85.16694, 38.29215]),
    crs: "EPSG:32616",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.942; dominant=crop:0.942; naip_count=2; center=(-85.17144,38.28765)."
  },
  v3_crop_060: {
    label: "v3_crop_060",
    aoi: ee.Geometry.Rectangle([-98.73999, 48.92466, -98.73099, 48.93366]),
    crs: "EPSG:32614",
    targetClass: "crop",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.941; dominant=crop:0.941; naip_count=4; center=(-98.73549,48.92916)."
  },
  v3_barren_001: {
    label: "v3_barren_001",
    aoi: ee.Geometry.Rectangle([-109.82310, 32.14291, -109.81410, 32.15191]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-109.81860,32.14741)."
  },
  v3_barren_002: {
    label: "v3_barren_002",
    aoi: ee.Geometry.Rectangle([-108.00210, 37.82596, -107.99310, 37.83496]),
    crs: "EPSG:32613",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-107.99760,37.83046)."
  },
  v3_barren_003: {
    label: "v3_barren_003",
    aoi: ee.Geometry.Rectangle([-114.23402, 32.43900, -114.22502, 32.44800]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-114.22952,32.44350)."
  },
  v3_barren_004: {
    label: "v3_barren_004",
    aoi: ee.Geometry.Rectangle([-116.25111, 33.13032, -116.24211, 33.13932]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-116.24661,33.13482)."
  },
  v3_barren_005: {
    label: "v3_barren_005",
    aoi: ee.Geometry.Rectangle([-112.43541, 41.50120, -112.42641, 41.51020]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-112.43091,41.50570)."
  },
  v3_barren_006: {
    label: "v3_barren_006",
    aoi: ee.Geometry.Rectangle([-120.68407, 42.79840, -120.67507, 42.80740]),
    crs: "EPSG:32610",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-120.67956,42.80290)."
  },
  v3_barren_007: {
    label: "v3_barren_007",
    aoi: ee.Geometry.Rectangle([-109.81752, 32.13870, -109.80852, 32.14770]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-109.81302,32.14320)."
  },
  v3_barren_008: {
    label: "v3_barren_008",
    aoi: ee.Geometry.Rectangle([-116.18913, 35.67195, -116.18013, 35.68095]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-116.18463,35.67645)."
  },
  v3_barren_009: {
    label: "v3_barren_009",
    aoi: ee.Geometry.Rectangle([-115.87603, 33.07670, -115.86703, 33.08570]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=4; center=(-115.87153,33.08120)."
  },
  v3_barren_010: {
    label: "v3_barren_010",
    aoi: ee.Geometry.Rectangle([-113.93844, 40.41306, -113.92944, 40.42206]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-113.93394,40.41756)."
  },
  v3_barren_011: {
    label: "v3_barren_011",
    aoi: ee.Geometry.Rectangle([-117.86094, 36.78229, -117.85194, 36.79129]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-117.85644,36.78679)."
  },
  v3_barren_012: {
    label: "v3_barren_012",
    aoi: ee.Geometry.Rectangle([-118.06448, 38.06571, -118.05548, 38.07471]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-118.05998,38.07021)."
  },
  v3_barren_013: {
    label: "v3_barren_013",
    aoi: ee.Geometry.Rectangle([-113.57017, 41.29519, -113.56117, 41.30419]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-113.56567,41.29969)."
  },
  v3_barren_014: {
    label: "v3_barren_014",
    aoi: ee.Geometry.Rectangle([-114.28248, 32.41547, -114.27348, 32.42447]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-114.27797,32.41997)."
  },
  v3_barren_015: {
    label: "v3_barren_015",
    aoi: ee.Geometry.Rectangle([-115.42091, 34.33080, -115.41191, 34.33980]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-115.41640,34.33530)."
  },
  v3_barren_016: {
    label: "v3_barren_016",
    aoi: ee.Geometry.Rectangle([-116.23476, 35.04951, -116.22576, 35.05851]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-116.23026,35.05401)."
  },
  v3_barren_017: {
    label: "v3_barren_017",
    aoi: ee.Geometry.Rectangle([-113.44382, 40.91777, -113.43482, 40.92677]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-113.43931,40.92228)."
  },
  v3_barren_018: {
    label: "v3_barren_018",
    aoi: ee.Geometry.Rectangle([-113.68627, 40.59286, -113.67727, 40.60186]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-113.68177,40.59736)."
  },
  v3_barren_019: {
    label: "v3_barren_019",
    aoi: ee.Geometry.Rectangle([-113.47344, 41.12460, -113.46444, 41.13360]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-113.46894,41.12910)."
  },
  v3_barren_020: {
    label: "v3_barren_020",
    aoi: ee.Geometry.Rectangle([-116.92757, 36.65439, -116.91857, 36.66339]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-116.92307,36.65889)."
  },
  v3_barren_021: {
    label: "v3_barren_021",
    aoi: ee.Geometry.Rectangle([-112.80902, 41.07012, -112.80002, 41.07912]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-112.80452,41.07462)."
  },
  v3_barren_022: {
    label: "v3_barren_022",
    aoi: ee.Geometry.Rectangle([-116.16924, 34.39095, -116.16024, 34.39995]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-116.16474,34.39545)."
  },
  v3_barren_023: {
    label: "v3_barren_023",
    aoi: ee.Geometry.Rectangle([-115.92410, 35.02522, -115.91510, 35.03422]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-115.91960,35.02972)."
  },
  v3_barren_024: {
    label: "v3_barren_024",
    aoi: ee.Geometry.Rectangle([-118.82985, 40.99804, -118.82085, 41.00704]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-118.82535,41.00254)."
  },
  v3_barren_025: {
    label: "v3_barren_025",
    aoi: ee.Geometry.Rectangle([-116.11712, 33.21120, -116.10812, 33.22020]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-116.11262,33.21571)."
  },
  v3_barren_026: {
    label: "v3_barren_026",
    aoi: ee.Geometry.Rectangle([-113.31323, 39.96768, -113.30423, 39.97668]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-113.30873,39.97218)."
  },
  v3_barren_027: {
    label: "v3_barren_027",
    aoi: ee.Geometry.Rectangle([-118.04730, 39.74545, -118.03830, 39.75445]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-118.04280,39.74995)."
  },
  v3_barren_028: {
    label: "v3_barren_028",
    aoi: ee.Geometry.Rectangle([-116.22973, 35.65506, -116.22073, 35.66406]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-116.22523,35.65956)."
  },
  v3_barren_029: {
    label: "v3_barren_029",
    aoi: ee.Geometry.Rectangle([-113.37826, 40.79035, -113.36926, 40.79935]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-113.37376,40.79485)."
  },
  v3_barren_030: {
    label: "v3_barren_030",
    aoi: ee.Geometry.Rectangle([-118.42295, 42.59638, -118.41395, 42.60538]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=2; center=(-118.41845,42.60088)."
  },
  v3_barren_031: {
    label: "v3_barren_031",
    aoi: ee.Geometry.Rectangle([-113.79641, 40.35076, -113.78741, 40.35976]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.79191,40.35526)."
  },
  v3_barren_032: {
    label: "v3_barren_032",
    aoi: ee.Geometry.Rectangle([-119.24513, 40.77819, -119.23613, 40.78719]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-119.24063,40.78269)."
  },
  v3_barren_033: {
    label: "v3_barren_033",
    aoi: ee.Geometry.Rectangle([-113.41141, 40.95495, -113.40241, 40.96395]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.40691,40.95945)."
  },
  v3_barren_034: {
    label: "v3_barren_034",
    aoi: ee.Geometry.Rectangle([-115.71901, 39.72226, -115.71001, 39.73126]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-115.71451,39.72676)."
  },
  v3_barren_035: {
    label: "v3_barren_035",
    aoi: ee.Geometry.Rectangle([-113.29265, 41.27780, -113.28365, 41.28680]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.28815,41.28230)."
  },
  v3_barren_036: {
    label: "v3_barren_036",
    aoi: ee.Geometry.Rectangle([-113.18306, 38.79546, -113.17406, 38.80446]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.17856,38.79996)."
  },
  v3_barren_037: {
    label: "v3_barren_037",
    aoi: ee.Geometry.Rectangle([-113.52657, 40.34147, -113.51757, 40.35047]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.52207,40.34597)."
  },
  v3_barren_038: {
    label: "v3_barren_038",
    aoi: ee.Geometry.Rectangle([-113.60575, 40.29275, -113.59675, 40.30175]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.60125,40.29725)."
  },
  v3_barren_039: {
    label: "v3_barren_039",
    aoi: ee.Geometry.Rectangle([-113.29050, 39.89652, -113.28150, 39.90552]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.28600,39.90102)."
  },
  v3_barren_040: {
    label: "v3_barren_040",
    aoi: ee.Geometry.Rectangle([-113.59785, 41.29135, -113.58885, 41.30035]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.59335,41.29585)."
  },
  v3_barren_041: {
    label: "v3_barren_041",
    aoi: ee.Geometry.Rectangle([-113.40254, 40.08510, -113.39354, 40.09410]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.39804,40.08960)."
  },
  v3_barren_042: {
    label: "v3_barren_042",
    aoi: ee.Geometry.Rectangle([-113.96758, 40.56594, -113.95858, 40.57494]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.96308,40.57044)."
  },
  v3_barren_043: {
    label: "v3_barren_043",
    aoi: ee.Geometry.Rectangle([-113.53510, 40.90592, -113.52610, 40.91492]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.53060,40.91042)."
  },
  v3_barren_044: {
    label: "v3_barren_044",
    aoi: ee.Geometry.Rectangle([-117.98970, 40.26079, -117.98070, 40.26979]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-117.98520,40.26529)."
  },
  v3_barren_045: {
    label: "v3_barren_045",
    aoi: ee.Geometry.Rectangle([-113.23685, 41.07863, -113.22785, 41.08763]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.23235,41.08313)."
  },
  v3_barren_046: {
    label: "v3_barren_046",
    aoi: ee.Geometry.Rectangle([-113.33836, 39.83595, -113.32936, 39.84495]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.33386,39.84045)."
  },
  v3_barren_047: {
    label: "v3_barren_047",
    aoi: ee.Geometry.Rectangle([-113.61147, 40.82167, -113.60247, 40.83067]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=barren:1.000; naip_count=1; center=(-113.60697,40.82617)."
  },
  v3_barren_048: {
    label: "v3_barren_048",
    aoi: ee.Geometry.Rectangle([-112.60886, 40.84112, -112.59986, 40.85012]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.999; dominant=barren:0.999; naip_count=1; center=(-112.60436,40.84562)."
  },
  v3_barren_049: {
    label: "v3_barren_049",
    aoi: ee.Geometry.Rectangle([-114.93315, 34.06727, -114.92415, 34.07627]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.998; dominant=barren:0.998; naip_count=2; center=(-114.92865,34.07177)."
  },
  v3_barren_050: {
    label: "v3_barren_050",
    aoi: ee.Geometry.Rectangle([-110.91023, 38.27195, -110.90123, 38.28095]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.998; dominant=barren:0.998; naip_count=1; center=(-110.90573,38.27645)."
  },
  v3_barren_051: {
    label: "v3_barren_051",
    aoi: ee.Geometry.Rectangle([-116.84988, 36.16102, -116.84088, 36.17002]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.995; dominant=barren:0.995; naip_count=2; center=(-116.84538,36.16552)."
  },
  v3_barren_052: {
    label: "v3_barren_052",
    aoi: ee.Geometry.Rectangle([-116.22248, 35.06071, -116.21348, 35.06971]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.994; dominant=barren:0.994; naip_count=4; center=(-116.21798,35.06521)."
  },
  v3_barren_053: {
    label: "v3_barren_053",
    aoi: ee.Geometry.Rectangle([-115.91887, 32.66259, -115.90987, 32.67159]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.993; dominant=barren:0.993; naip_count=2; center=(-115.91437,32.66709)."
  },
  v3_barren_054: {
    label: "v3_barren_054",
    aoi: ee.Geometry.Rectangle([-113.81491, 40.34649, -113.80591, 40.35549]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.993; dominant=barren:0.993; naip_count=2; center=(-113.81041,40.35099)."
  },
  v3_barren_055: {
    label: "v3_barren_055",
    aoi: ee.Geometry.Rectangle([-116.22107, 32.95752, -116.21207, 32.96652]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.992; dominant=barren:0.992; naip_count=2; center=(-116.21657,32.96202)."
  },
  v3_barren_056: {
    label: "v3_barren_056",
    aoi: ee.Geometry.Rectangle([-118.14104, 38.26374, -118.13204, 38.27274]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.991; dominant=barren:0.991; naip_count=1; center=(-118.13654,38.26824)."
  },
  v3_barren_057: {
    label: "v3_barren_057",
    aoi: ee.Geometry.Rectangle([-113.34484, 38.63221, -113.33584, 38.64121]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.991; dominant=barren:0.991; naip_count=1; center=(-113.34034,38.63671)."
  },
  v3_barren_058: {
    label: "v3_barren_058",
    aoi: ee.Geometry.Rectangle([-112.34891, 41.49439, -112.33991, 41.50339]),
    crs: "EPSG:32612",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.989; dominant=barren:0.989; naip_count=2; center=(-112.34441,41.49889)."
  },
  v3_barren_059: {
    label: "v3_barren_059",
    aoi: ee.Geometry.Rectangle([-115.10691, 34.14931, -115.09791, 34.15831]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.989; dominant=barren:0.989; naip_count=2; center=(-115.10241,34.15381)."
  },
  v3_barren_060: {
    label: "v3_barren_060",
    aoi: ee.Geometry.Rectangle([-116.16786, 32.97780, -116.15886, 32.98680]),
    crs: "EPSG:32611",
    targetClass: "barren",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.989; dominant=barren:0.989; naip_count=2; center=(-116.16336,32.98230)."
  },
  v3_water_001: {
    label: "v3_water_001",
    aoi: ee.Geometry.Rectangle([-123.56385, 46.24989, -123.55485, 46.25889]),
    crs: "EPSG:32610",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=10; center=(-123.55935,46.25439)."
  },
  v3_water_002: {
    label: "v3_water_002",
    aoi: ee.Geometry.Rectangle([-90.57031, 29.24862, -90.56131, 29.25762]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=8; center=(-90.56581,29.25312)."
  },
  v3_water_003: {
    label: "v3_water_003",
    aoi: ee.Geometry.Rectangle([-92.75122, 29.60020, -92.74222, 29.60920]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-92.74672,29.60470)."
  },
  v3_water_004: {
    label: "v3_water_004",
    aoi: ee.Geometry.Rectangle([-82.44490, 27.01323, -82.43590, 27.02223]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-82.44040,27.01773)."
  },
  v3_water_005: {
    label: "v3_water_005",
    aoi: ee.Geometry.Rectangle([-90.00088, 29.19977, -89.99188, 29.20877]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-89.99638,29.20427)."
  },
  v3_water_006: {
    label: "v3_water_006",
    aoi: ee.Geometry.Rectangle([-68.81276, 43.84046, -68.80376, 43.84946]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-68.80826,43.84496)."
  },
  v3_water_007: {
    label: "v3_water_007",
    aoi: ee.Geometry.Rectangle([-81.15493, 25.37177, -81.14593, 25.38077]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-81.15044,25.37627)."
  },
  v3_water_008: {
    label: "v3_water_008",
    aoi: ee.Geometry.Rectangle([-68.44398, 44.07943, -68.43498, 44.08843]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-68.43948,44.08393)."
  },
  v3_water_009: {
    label: "v3_water_009",
    aoi: ee.Geometry.Rectangle([-88.35731, 46.87660, -88.34831, 46.88560]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-88.35281,46.88110)."
  },
  v3_water_010: {
    label: "v3_water_010",
    aoi: ee.Geometry.Rectangle([-83.54878, 44.18332, -83.53978, 44.19232]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-83.54428,44.18782)."
  },
  v3_water_011: {
    label: "v3_water_011",
    aoi: ee.Geometry.Rectangle([-75.94807, 35.50328, -75.93907, 35.51228]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-75.94357,35.50779)."
  },
  v3_water_012: {
    label: "v3_water_012",
    aoi: ee.Geometry.Rectangle([-76.00846, 39.52590, -75.99946, 39.53490]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-76.00396,39.53040)."
  },
  v3_water_013: {
    label: "v3_water_013",
    aoi: ee.Geometry.Rectangle([-124.07241, 46.92828, -124.06341, 46.93728]),
    crs: "EPSG:32610",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-124.06791,46.93278)."
  },
  v3_water_014: {
    label: "v3_water_014",
    aoi: ee.Geometry.Rectangle([-94.77929, 29.55914, -94.77029, 29.56814]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-94.77479,29.56364)."
  },
  v3_water_015: {
    label: "v3_water_015",
    aoi: ee.Geometry.Rectangle([-86.63328, 45.79173, -86.62428, 45.80073]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-86.62878,45.79623)."
  },
  v3_water_016: {
    label: "v3_water_016",
    aoi: ee.Geometry.Rectangle([-115.74782, 33.23189, -115.73882, 33.24089]),
    crs: "EPSG:32611",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-115.74332,33.23639)."
  },
  v3_water_017: {
    label: "v3_water_017",
    aoi: ee.Geometry.Rectangle([-111.55891, 46.43386, -111.54991, 46.44286]),
    crs: "EPSG:32612",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-111.55441,46.43836)."
  },
  v3_water_018: {
    label: "v3_water_018",
    aoi: ee.Geometry.Rectangle([-124.30820, 40.67967, -124.29920, 40.68867]),
    crs: "EPSG:32610",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-124.30370,40.68417)."
  },
  v3_water_019: {
    label: "v3_water_019",
    aoi: ee.Geometry.Rectangle([-122.69295, 37.87552, -122.68395, 37.88452]),
    crs: "EPSG:32610",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-122.68845,37.88002)."
  },
  v3_water_020: {
    label: "v3_water_020",
    aoi: ee.Geometry.Rectangle([-81.19808, 31.42752, -81.18908, 31.43652]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-81.19358,31.43202)."
  },
  v3_water_021: {
    label: "v3_water_021",
    aoi: ee.Geometry.Rectangle([-68.29162, 44.43458, -68.28262, 44.44358]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-68.28712,44.43908)."
  },
  v3_water_022: {
    label: "v3_water_022",
    aoi: ee.Geometry.Rectangle([-87.63142, 47.36835, -87.62242, 47.37735]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-87.62692,47.37285)."
  },
  v3_water_023: {
    label: "v3_water_023",
    aoi: ee.Geometry.Rectangle([-100.42773, 44.84947, -100.41873, 44.85847]),
    crs: "EPSG:32614",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-100.42323,44.85397)."
  },
  v3_water_024: {
    label: "v3_water_024",
    aoi: ee.Geometry.Rectangle([-76.24225, 39.06133, -76.23325, 39.07033]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-76.23775,39.06583)."
  },
  v3_water_025: {
    label: "v3_water_025",
    aoi: ee.Geometry.Rectangle([-71.38514, 41.43642, -71.37614, 41.44542]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=4; center=(-71.38064,41.44092)."
  },
  v3_water_026: {
    label: "v3_water_026",
    aoi: ee.Geometry.Rectangle([-75.84751, 37.25228, -75.83851, 37.26128]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=3; center=(-75.84301,37.25678)."
  },
  v3_water_027: {
    label: "v3_water_027",
    aoi: ee.Geometry.Rectangle([-88.84577, 30.24521, -88.83677, 30.25421]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=3; center=(-88.84127,30.24971)."
  },
  v3_water_028: {
    label: "v3_water_028",
    aoi: ee.Geometry.Rectangle([-75.40719, 39.15290, -75.39819, 39.16190]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-75.40269,39.15740)."
  },
  v3_water_029: {
    label: "v3_water_029",
    aoi: ee.Geometry.Rectangle([-72.53503, 40.92425, -72.52603, 40.93325]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-72.53053,40.92875)."
  },
  v3_water_030: {
    label: "v3_water_030",
    aoi: ee.Geometry.Rectangle([-89.51108, 29.58580, -89.50208, 29.59480]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-89.50658,29.59030)."
  },
  v3_water_031: {
    label: "v3_water_031",
    aoi: ee.Geometry.Rectangle([-71.52100, 41.25016, -71.51200, 41.25916]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-71.51650,41.25466)."
  },
  v3_water_032: {
    label: "v3_water_032",
    aoi: ee.Geometry.Rectangle([-90.67568, 47.00488, -90.66668, 47.01388]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-90.67118,47.00938)."
  },
  v3_water_033: {
    label: "v3_water_033",
    aoi: ee.Geometry.Rectangle([-70.31388, 43.47633, -70.30488, 43.48533]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-70.30938,43.48083)."
  },
  v3_water_034: {
    label: "v3_water_034",
    aoi: ee.Geometry.Rectangle([-90.22893, 29.84015, -90.21993, 29.84915]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-90.22443,29.84465)."
  },
  v3_water_035: {
    label: "v3_water_035",
    aoi: ee.Geometry.Rectangle([-75.49768, 35.78779, -75.48868, 35.79679]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-75.49318,35.79229)."
  },
  v3_water_036: {
    label: "v3_water_036",
    aoi: ee.Geometry.Rectangle([-80.51804, 28.51546, -80.50904, 28.52446]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-80.51354,28.51997)."
  },
  v3_water_037: {
    label: "v3_water_037",
    aoi: ee.Geometry.Rectangle([-71.14054, 43.78309, -71.13154, 43.79209]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-71.13604,43.78759)."
  },
  v3_water_038: {
    label: "v3_water_038",
    aoi: ee.Geometry.Rectangle([-78.34840, 43.43514, -78.33940, 43.44414]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-78.34391,43.43964)."
  },
  v3_water_039: {
    label: "v3_water_039",
    aoi: ee.Geometry.Rectangle([-87.38529, 45.25295, -87.37629, 45.26195]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-87.38079,45.25745)."
  },
  v3_water_040: {
    label: "v3_water_040",
    aoi: ee.Geometry.Rectangle([-80.92154, 41.88386, -80.91254, 41.89286]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-80.91704,41.88836)."
  },
  v3_water_041: {
    label: "v3_water_041",
    aoi: ee.Geometry.Rectangle([-81.29470, 29.98071, -81.28570, 29.98971]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-81.29020,29.98521)."
  },
  v3_water_042: {
    label: "v3_water_042",
    aoi: ee.Geometry.Rectangle([-89.14423, 29.87649, -89.13523, 29.88549]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-89.13973,29.88099)."
  },
  v3_water_043: {
    label: "v3_water_043",
    aoi: ee.Geometry.Rectangle([-89.53895, 29.21627, -89.52995, 29.22527]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-89.53445,29.22077)."
  },
  v3_water_044: {
    label: "v3_water_044",
    aoi: ee.Geometry.Rectangle([-70.02864, 43.83440, -70.01964, 43.84340]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-70.02414,43.83890)."
  },
  v3_water_045: {
    label: "v3_water_045",
    aoi: ee.Geometry.Rectangle([-75.65215, 35.79832, -75.64315, 35.80732]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-75.64765,35.80282)."
  },
  v3_water_046: {
    label: "v3_water_046",
    aoi: ee.Geometry.Rectangle([-122.62042, 47.18657, -122.61142, 47.19557]),
    crs: "EPSG:32610",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-122.61592,47.19107)."
  },
  v3_water_047: {
    label: "v3_water_047",
    aoi: ee.Geometry.Rectangle([-122.62256, 48.01127, -122.61356, 48.02027]),
    crs: "EPSG:32610",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-122.61806,48.01578)."
  },
  v3_water_048: {
    label: "v3_water_048",
    aoi: ee.Geometry.Rectangle([-68.83615, 43.81765, -68.82715, 43.82665]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-68.83165,43.82215)."
  },
  v3_water_049: {
    label: "v3_water_049",
    aoi: ee.Geometry.Rectangle([-97.02433, 27.96034, -97.01533, 27.96934]),
    crs: "EPSG:32614",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-97.01983,27.96484)."
  },
  v3_water_050: {
    label: "v3_water_050",
    aoi: ee.Geometry.Rectangle([-90.81724, 47.02007, -90.80824, 47.02907]),
    crs: "EPSG:32615",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-90.81274,47.02457)."
  },
  v3_water_051: {
    label: "v3_water_051",
    aoi: ee.Geometry.Rectangle([-82.24429, 26.52735, -82.23529, 26.53635]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-82.23978,26.53185)."
  },
  v3_water_052: {
    label: "v3_water_052",
    aoi: ee.Geometry.Rectangle([-85.24217, 46.78971, -85.23317, 46.79871]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-85.23767,46.79421)."
  },
  v3_water_053: {
    label: "v3_water_053",
    aoi: ee.Geometry.Rectangle([-85.38969, 46.73255, -85.38069, 46.74155]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-85.38519,46.73705)."
  },
  v3_water_054: {
    label: "v3_water_054",
    aoi: ee.Geometry.Rectangle([-70.71312, 41.54333, -70.70412, 41.55233]),
    crs: "EPSG:32619",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-70.70861,41.54783)."
  },
  v3_water_055: {
    label: "v3_water_055",
    aoi: ee.Geometry.Rectangle([-122.35974, 37.10972, -122.35074, 37.11872]),
    crs: "EPSG:32610",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-122.35524,37.11423)."
  },
  v3_water_056: {
    label: "v3_water_056",
    aoi: ee.Geometry.Rectangle([-75.77436, 36.25530, -75.76536, 36.26430]),
    crs: "EPSG:32618",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-75.76986,36.25980)."
  },
  v3_water_057: {
    label: "v3_water_057",
    aoi: ee.Geometry.Rectangle([-88.35476, 44.07826, -88.34576, 44.08726]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-88.35026,44.08276)."
  },
  v3_water_058: {
    label: "v3_water_058",
    aoi: ee.Geometry.Rectangle([-80.72105, 28.85888, -80.71205, 28.86788]),
    crs: "EPSG:32617",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-80.71655,28.86338)."
  },
  v3_water_059: {
    label: "v3_water_059",
    aoi: ee.Geometry.Rectangle([-87.49938, 46.72242, -87.49038, 46.73142]),
    crs: "EPSG:32616",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-87.49487,46.72692)."
  },
  v3_water_060: {
    label: "v3_water_060",
    aoi: ee.Geometry.Rectangle([-122.14547, 36.93042, -122.13647, 36.93942]),
    crs: "EPSG:32610",
    targetClass: "water",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=water:1.000; naip_count=2; center=(-122.14096,36.93492)."
  },
  v3_urban_001: {
    label: "v3_urban_001",
    aoi: ee.Geometry.Rectangle([-122.51174, 45.62542, -122.50274, 45.63442]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=5; center=(-122.50724,45.62992)."
  },
  v3_urban_002: {
    label: "v3_urban_002",
    aoi: ee.Geometry.Rectangle([-71.39956, 41.87355, -71.39056, 41.88255]),
    crs: "EPSG:32619",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=5; center=(-71.39506,41.87805)."
  },
  v3_urban_003: {
    label: "v3_urban_003",
    aoi: ee.Geometry.Rectangle([-83.21277, 42.56079, -83.20377, 42.56979]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=4; center=(-83.20827,42.56530)."
  },
  v3_urban_004: {
    label: "v3_urban_004",
    aoi: ee.Geometry.Rectangle([-73.31945, 40.75887, -73.31045, 40.76787]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=4; center=(-73.31495,40.76337)."
  },
  v3_urban_005: {
    label: "v3_urban_005",
    aoi: ee.Geometry.Rectangle([-86.25698, 39.89400, -86.24798, 39.90300]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=4; center=(-86.25248,39.89850)."
  },
  v3_urban_006: {
    label: "v3_urban_006",
    aoi: ee.Geometry.Rectangle([-122.29243, 38.30846, -122.28343, 38.31746]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=4; center=(-122.28793,38.31296)."
  },
  v3_urban_007: {
    label: "v3_urban_007",
    aoi: ee.Geometry.Rectangle([-88.04804, 42.98962, -88.03904, 42.99862]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=4; center=(-88.04354,42.99411)."
  },
  v3_urban_008: {
    label: "v3_urban_008",
    aoi: ee.Geometry.Rectangle([-88.03256, 43.07518, -88.02356, 43.08418]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-88.02806,43.07968)."
  },
  v3_urban_009: {
    label: "v3_urban_009",
    aoi: ee.Geometry.Rectangle([-111.71029, 33.39629, -111.70129, 33.40529]),
    crs: "EPSG:32612",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-111.70579,33.40079)."
  },
  v3_urban_010: {
    label: "v3_urban_010",
    aoi: ee.Geometry.Rectangle([-93.89045, 29.95132, -93.88145, 29.96032]),
    crs: "EPSG:32615",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-93.88595,29.95582)."
  },
  v3_urban_011: {
    label: "v3_urban_011",
    aoi: ee.Geometry.Rectangle([-97.20943, 31.48678, -97.20043, 31.49578]),
    crs: "EPSG:32614",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-97.20493,31.49128)."
  },
  v3_urban_012: {
    label: "v3_urban_012",
    aoi: ee.Geometry.Rectangle([-122.38653, 47.56888, -122.37753, 47.57788]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-122.38203,47.57338)."
  },
  v3_urban_013: {
    label: "v3_urban_013",
    aoi: ee.Geometry.Rectangle([-80.70189, 28.35408, -80.69289, 28.36308]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-80.69739,28.35858)."
  },
  v3_urban_014: {
    label: "v3_urban_014",
    aoi: ee.Geometry.Rectangle([-106.61929, 35.07199, -106.61029, 35.08099]),
    crs: "EPSG:32613",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-106.61479,35.07649)."
  },
  v3_urban_015: {
    label: "v3_urban_015",
    aoi: ee.Geometry.Rectangle([-90.01452, 35.02637, -90.00552, 35.03537]),
    crs: "EPSG:32615",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-90.01001,35.03087)."
  },
  v3_urban_016: {
    label: "v3_urban_016",
    aoi: ee.Geometry.Rectangle([-95.93288, 36.09221, -95.92388, 36.10121]),
    crs: "EPSG:32615",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=1.000; dominant=urban:1.000; naip_count=2; center=(-95.92838,36.09671)."
  },
  v3_urban_017: {
    label: "v3_urban_017",
    aoi: ee.Geometry.Rectangle([-111.30938, 47.53016, -111.30038, 47.53916]),
    crs: "EPSG:32612",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.997; dominant=urban:0.997; naip_count=2; center=(-111.30488,47.53466)."
  },
  v3_urban_018: {
    label: "v3_urban_018",
    aoi: ee.Geometry.Rectangle([-79.86949, 34.29485, -79.86049, 34.30385]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.997; dominant=urban:0.997; naip_count=2; center=(-79.86499,34.29935)."
  },
  v3_urban_019: {
    label: "v3_urban_019",
    aoi: ee.Geometry.Rectangle([-80.36002, 25.76323, -80.35102, 25.77223]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.996; dominant=urban:0.996; naip_count=2; center=(-80.35552,25.76773)."
  },
  v3_urban_020: {
    label: "v3_urban_020",
    aoi: ee.Geometry.Rectangle([-117.65468, 34.10369, -117.64568, 34.11269]),
    crs: "EPSG:32611",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.996; dominant=urban:0.996; naip_count=2; center=(-117.65018,34.10819)."
  },
  v3_urban_021: {
    label: "v3_urban_021",
    aoi: ee.Geometry.Rectangle([-92.65078, 33.19918, -92.64178, 33.20818]),
    crs: "EPSG:32615",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.995; dominant=urban:0.995; naip_count=2; center=(-92.64628,33.20368)."
  },
  v3_urban_022: {
    label: "v3_urban_022",
    aoi: ee.Geometry.Rectangle([-122.13113, 37.88736, -122.12213, 37.89636]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.994; dominant=urban:0.994; naip_count=4; center=(-122.12663,37.89186)."
  },
  v3_urban_023: {
    label: "v3_urban_023",
    aoi: ee.Geometry.Rectangle([-122.58049, 45.44727, -122.57149, 45.45627]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.994; dominant=urban:0.994; naip_count=2; center=(-122.57599,45.45177)."
  },
  v3_urban_024: {
    label: "v3_urban_024",
    aoi: ee.Geometry.Rectangle([-81.52988, 41.43736, -81.52088, 41.44636]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.992; dominant=urban:0.992; naip_count=4; center=(-81.52538,41.44186)."
  },
  v3_urban_025: {
    label: "v3_urban_025",
    aoi: ee.Geometry.Rectangle([-95.87350, 36.01983, -95.86450, 36.02883]),
    crs: "EPSG:32615",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.985; dominant=urban:0.985; naip_count=4; center=(-95.86900,36.02433)."
  },
  v3_urban_026: {
    label: "v3_urban_026",
    aoi: ee.Geometry.Rectangle([-83.80263, 39.90349, -83.79363, 39.91249]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.985; dominant=urban:0.985; naip_count=2; center=(-83.79813,39.90799)."
  },
  v3_urban_027: {
    label: "v3_urban_027",
    aoi: ee.Geometry.Rectangle([-76.59936, 40.14279, -76.59036, 40.15179]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.985; dominant=urban:0.985; naip_count=1; center=(-76.59486,40.14729)."
  },
  v3_urban_028: {
    label: "v3_urban_028",
    aoi: ee.Geometry.Rectangle([-117.49557, 33.89994, -117.48657, 33.90894]),
    crs: "EPSG:32611",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.985; dominant=urban:0.985; naip_count=2; center=(-117.49107,33.90444)."
  },
  v3_urban_029: {
    label: "v3_urban_029",
    aoi: ee.Geometry.Rectangle([-77.55940, 37.63210, -77.55040, 37.64110]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.981; dominant=urban:0.981; naip_count=4; center=(-77.55490,37.63660)."
  },
  v3_urban_030: {
    label: "v3_urban_030",
    aoi: ee.Geometry.Rectangle([-123.05476, 44.91382, -123.04576, 44.92282]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.978; dominant=urban:0.978; naip_count=2; center=(-123.05026,44.91832)."
  },
  v3_urban_031: {
    label: "v3_urban_031",
    aoi: ee.Geometry.Rectangle([-77.40646, 37.22212, -77.39746, 37.23112]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.978; dominant=urban:0.978; naip_count=2; center=(-77.40196,37.22662)."
  },
  v3_urban_032: {
    label: "v3_urban_032",
    aoi: ee.Geometry.Rectangle([-73.74639, 40.73081, -73.73739, 40.73981]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.974; dominant=urban:0.974; naip_count=3; center=(-73.74188,40.73531)."
  },
  v3_urban_033: {
    label: "v3_urban_033",
    aoi: ee.Geometry.Rectangle([-75.38543, 39.97820, -75.37643, 39.98720]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.972; dominant=urban:0.972; naip_count=2; center=(-75.38093,39.98270)."
  },
  v3_urban_034: {
    label: "v3_urban_034",
    aoi: ee.Geometry.Rectangle([-87.85804, 42.17704, -87.84904, 42.18604]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.971; dominant=urban:0.971; naip_count=4; center=(-87.85354,42.18154)."
  },
  v3_urban_035: {
    label: "v3_urban_035",
    aoi: ee.Geometry.Rectangle([-117.34705, 34.42178, -117.33805, 34.43078]),
    crs: "EPSG:32611",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.969; dominant=urban:0.969; naip_count=2; center=(-117.34255,34.42628)."
  },
  v3_urban_036: {
    label: "v3_urban_036",
    aoi: ee.Geometry.Rectangle([-105.05615, 39.91070, -105.04715, 39.91970]),
    crs: "EPSG:32613",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.969; dominant=urban:0.969; naip_count=2; center=(-105.05164,39.91520)."
  },
  v3_urban_037: {
    label: "v3_urban_037",
    aoi: ee.Geometry.Rectangle([-85.64616, 30.09239, -85.63716, 30.10139]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.965; dominant=urban:0.965; naip_count=2; center=(-85.64166,30.09689)."
  },
  v3_urban_038: {
    label: "v3_urban_038",
    aoi: ee.Geometry.Rectangle([-82.72878, 27.91111, -82.71978, 27.92011]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.961; dominant=urban:0.961; naip_count=2; center=(-82.72428,27.91561)."
  },
  v3_urban_039: {
    label: "v3_urban_039",
    aoi: ee.Geometry.Rectangle([-83.65169, 42.23485, -83.64269, 42.24385]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.961; dominant=urban:0.961; naip_count=2; center=(-83.64719,42.23935)."
  },
  v3_urban_040: {
    label: "v3_urban_040",
    aoi: ee.Geometry.Rectangle([-91.20917, 40.79044, -91.20017, 40.79944]),
    crs: "EPSG:32615",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.959; dominant=urban:0.959; naip_count=2; center=(-91.20467,40.79494)."
  },
  v3_urban_041: {
    label: "v3_urban_041",
    aoi: ee.Geometry.Rectangle([-119.74094, 39.44278, -119.73194, 39.45178]),
    crs: "EPSG:32611",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.958; dominant=urban:0.958; naip_count=1; center=(-119.73644,39.44728)."
  },
  v3_urban_042: {
    label: "v3_urban_042",
    aoi: ee.Geometry.Rectangle([-76.31928, 36.79745, -76.31028, 36.80645]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.956; dominant=urban:0.956; naip_count=4; center=(-76.31478,36.80195)."
  },
  v3_urban_043: {
    label: "v3_urban_043",
    aoi: ee.Geometry.Rectangle([-77.08017, 39.01819, -77.07117, 39.02719]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.944; dominant=urban:0.944; naip_count=2; center=(-77.07567,39.02268)."
  },
  v3_urban_044: {
    label: "v3_urban_044",
    aoi: ee.Geometry.Rectangle([-121.23798, 37.90547, -121.22898, 37.91447]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.941; dominant=urban:0.941; naip_count=2; center=(-121.23348,37.90997)."
  },
  v3_urban_045: {
    label: "v3_urban_045",
    aoi: ee.Geometry.Rectangle([-87.78705, 30.87993, -87.77805, 30.88893]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.935; dominant=urban:0.935; naip_count=2; center=(-87.78255,30.88443)."
  },
  v3_urban_046: {
    label: "v3_urban_046",
    aoi: ee.Geometry.Rectangle([-89.48619, 41.36789, -89.47719, 41.37689]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.934; dominant=urban:0.934; naip_count=4; center=(-89.48169,41.37239)."
  },
  v3_urban_047: {
    label: "v3_urban_047",
    aoi: ee.Geometry.Rectangle([-84.07870, 33.98513, -84.06970, 33.99413]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.920; dominant=urban:0.920; naip_count=2; center=(-84.07420,33.98963)."
  },
  v3_urban_048: {
    label: "v3_urban_048",
    aoi: ee.Geometry.Rectangle([-98.65532, 29.42649, -98.64632, 29.43549]),
    crs: "EPSG:32614",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.915; dominant=urban:0.915; naip_count=3; center=(-98.65082,29.43099)."
  },
  v3_urban_049: {
    label: "v3_urban_049",
    aoi: ee.Geometry.Rectangle([-81.84955, 40.25020, -81.84055, 40.25920]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.911; dominant=urban:0.911; naip_count=4; center=(-81.84505,40.25470)."
  },
  v3_urban_050: {
    label: "v3_urban_050",
    aoi: ee.Geometry.Rectangle([-117.63587, 47.62420, -117.62687, 47.63320]),
    crs: "EPSG:32611",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.910; dominant=urban:0.910; naip_count=8; center=(-117.63137,47.62870)."
  },
  v3_urban_051: {
    label: "v3_urban_051",
    aoi: ee.Geometry.Rectangle([-121.89824, 37.66051, -121.88924, 37.66951]),
    crs: "EPSG:32610",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.910; dominant=urban:0.910; naip_count=2; center=(-121.89374,37.66501)."
  },
  v3_urban_052: {
    label: "v3_urban_052",
    aoi: ee.Geometry.Rectangle([-73.28387, 41.13955, -73.27487, 41.14855]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.897; dominant=urban:0.897; naip_count=2; center=(-73.27937,41.14405)."
  },
  v3_urban_053: {
    label: "v3_urban_053",
    aoi: ee.Geometry.Rectangle([-87.74500, 38.98917, -87.73600, 38.99817]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.888; dominant=urban:0.888; naip_count=4; center=(-87.74050,38.99367)."
  },
  v3_urban_054: {
    label: "v3_urban_054",
    aoi: ee.Geometry.Rectangle([-83.77916, 39.95303, -83.77016, 39.96203]),
    crs: "EPSG:32617",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.884; dominant=urban:0.884; naip_count=2; center=(-83.77466,39.95753)."
  },
  v3_urban_055: {
    label: "v3_urban_055",
    aoi: ee.Geometry.Rectangle([-84.63074, 39.10551, -84.62174, 39.11451]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.883; dominant=urban:0.883; naip_count=8; center=(-84.62624,39.11001)."
  },
  v3_urban_056: {
    label: "v3_urban_056",
    aoi: ee.Geometry.Rectangle([-88.20153, 34.80912, -88.19253, 34.81812]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.879; dominant=urban:0.879; naip_count=6; center=(-88.19702,34.81362)."
  },
  v3_urban_057: {
    label: "v3_urban_057",
    aoi: ee.Geometry.Rectangle([-74.40680, 40.90449, -74.39780, 40.91349]),
    crs: "EPSG:32618",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.879; dominant=urban:0.879; naip_count=2; center=(-74.40230,40.90899)."
  },
  v3_urban_058: {
    label: "v3_urban_058",
    aoi: ee.Geometry.Rectangle([-117.23924, 32.80911, -117.23024, 32.81811]),
    crs: "EPSG:32611",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.876; dominant=urban:0.876; naip_count=4; center=(-117.23474,32.81361)."
  },
  v3_urban_059: {
    label: "v3_urban_059",
    aoi: ee.Geometry.Rectangle([-88.40562, 44.25046, -88.39662, 44.25946]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.874; dominant=urban:0.874; naip_count=4; center=(-88.40112,44.25496)."
  },
  v3_urban_060: {
    label: "v3_urban_060",
    aoi: ee.Geometry.Rectangle([-85.38321, 31.22193, -85.37421, 31.23093]),
    crs: "EPSG:32616",
    targetClass: "urban",
    visualSubtype: "nlcd_screened",
    priority: 1,
    notes: "V3 screened candidate; target_prop=0.870; dominant=urban:0.870; naip_count=4; center=(-85.37871,31.22643)."
  }
};

var REGION_GROUPS = {
  expansion_v3_01: [
    "v3_tree_001",
    "v3_low_vegetation_001",
    "v3_crop_001",
    "v3_barren_001",
    "v3_water_001",
    "v3_urban_001",
    "v3_tree_002",
    "v3_low_vegetation_002",
    "v3_crop_002",
    "v3_barren_002",
    "v3_water_002",
    "v3_urban_002"
  ],
  expansion_v3_02: [
    "v3_tree_003",
    "v3_low_vegetation_003",
    "v3_crop_003",
    "v3_barren_003",
    "v3_water_003",
    "v3_urban_003",
    "v3_tree_004",
    "v3_low_vegetation_004",
    "v3_crop_004",
    "v3_barren_004",
    "v3_water_004",
    "v3_urban_004"
  ],
  expansion_v3_03: [
    "v3_tree_005",
    "v3_low_vegetation_005",
    "v3_crop_005",
    "v3_barren_005",
    "v3_water_005",
    "v3_urban_005",
    "v3_tree_006",
    "v3_low_vegetation_006",
    "v3_crop_006",
    "v3_barren_006",
    "v3_water_006",
    "v3_urban_006"
  ],
  expansion_v3_04: [
    "v3_tree_007",
    "v3_low_vegetation_007",
    "v3_crop_007",
    "v3_barren_007",
    "v3_water_007",
    "v3_urban_007",
    "v3_tree_008",
    "v3_low_vegetation_008",
    "v3_crop_008",
    "v3_barren_008",
    "v3_water_008",
    "v3_urban_008"
  ],
  expansion_v3_05: [
    "v3_tree_009",
    "v3_low_vegetation_009",
    "v3_crop_009",
    "v3_barren_009",
    "v3_water_009",
    "v3_urban_009",
    "v3_tree_010",
    "v3_low_vegetation_010",
    "v3_crop_010",
    "v3_barren_010",
    "v3_water_010",
    "v3_urban_010"
  ],
  expansion_v3_06: [
    "v3_tree_011",
    "v3_low_vegetation_011",
    "v3_crop_011",
    "v3_barren_011",
    "v3_water_011",
    "v3_urban_011",
    "v3_tree_012",
    "v3_low_vegetation_012",
    "v3_crop_012",
    "v3_barren_012",
    "v3_water_012",
    "v3_urban_012"
  ],
  expansion_v3_07: [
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
  ],
  expansion_v3_08: [
    "v3_tree_015",
    "v3_low_vegetation_015",
    "v3_crop_015",
    "v3_barren_015",
    "v3_water_015",
    "v3_urban_015",
    "v3_tree_016",
    "v3_low_vegetation_016",
    "v3_crop_016",
    "v3_barren_016",
    "v3_water_016",
    "v3_urban_016"
  ],
  expansion_v3_09: [
    "v3_tree_017",
    "v3_low_vegetation_017",
    "v3_crop_017",
    "v3_barren_017",
    "v3_water_017",
    "v3_urban_017",
    "v3_tree_018",
    "v3_low_vegetation_018",
    "v3_crop_018",
    "v3_barren_018",
    "v3_water_018",
    "v3_urban_018"
  ],
  expansion_v3_10: [
    "v3_tree_019",
    "v3_low_vegetation_019",
    "v3_crop_019",
    "v3_barren_019",
    "v3_water_019",
    "v3_urban_019",
    "v3_tree_020",
    "v3_low_vegetation_020",
    "v3_crop_020",
    "v3_barren_020",
    "v3_water_020",
    "v3_urban_020"
  ],
  expansion_v3_11: [
    "v3_tree_021",
    "v3_low_vegetation_021",
    "v3_crop_021",
    "v3_barren_021",
    "v3_water_021",
    "v3_urban_021",
    "v3_tree_022",
    "v3_low_vegetation_022",
    "v3_crop_022",
    "v3_barren_022",
    "v3_water_022",
    "v3_urban_022"
  ],
  expansion_v3_12: [
    "v3_tree_023",
    "v3_low_vegetation_023",
    "v3_crop_023",
    "v3_barren_023",
    "v3_water_023",
    "v3_urban_023",
    "v3_tree_024",
    "v3_low_vegetation_024",
    "v3_crop_024",
    "v3_barren_024",
    "v3_water_024",
    "v3_urban_024"
  ],
  expansion_v3_13: [
    "v3_tree_025",
    "v3_low_vegetation_025",
    "v3_crop_025",
    "v3_barren_025",
    "v3_water_025",
    "v3_urban_025",
    "v3_tree_026",
    "v3_low_vegetation_026",
    "v3_crop_026",
    "v3_barren_026",
    "v3_water_026",
    "v3_urban_026"
  ],
  expansion_v3_14: [
    "v3_tree_027",
    "v3_low_vegetation_027",
    "v3_crop_027",
    "v3_barren_027",
    "v3_water_027",
    "v3_urban_027",
    "v3_tree_028",
    "v3_low_vegetation_028",
    "v3_crop_028",
    "v3_barren_028",
    "v3_water_028",
    "v3_urban_028"
  ],
  expansion_v3_15: [
    "v3_tree_029",
    "v3_low_vegetation_029",
    "v3_crop_029",
    "v3_barren_029",
    "v3_water_029",
    "v3_urban_029",
    "v3_tree_030",
    "v3_low_vegetation_030",
    "v3_crop_030",
    "v3_barren_030",
    "v3_water_030",
    "v3_urban_030"
  ],
  expansion_v3_16: [
    "v3_tree_031",
    "v3_low_vegetation_031",
    "v3_crop_031",
    "v3_barren_031",
    "v3_water_031",
    "v3_urban_031",
    "v3_tree_032",
    "v3_low_vegetation_032",
    "v3_crop_032",
    "v3_barren_032",
    "v3_water_032",
    "v3_urban_032"
  ],
  expansion_v3_17: [
    "v3_tree_033",
    "v3_low_vegetation_033",
    "v3_crop_033",
    "v3_barren_033",
    "v3_water_033",
    "v3_urban_033",
    "v3_tree_034",
    "v3_low_vegetation_034",
    "v3_crop_034",
    "v3_barren_034",
    "v3_water_034",
    "v3_urban_034"
  ],
  expansion_v3_18: [
    "v3_tree_035",
    "v3_low_vegetation_035",
    "v3_crop_035",
    "v3_barren_035",
    "v3_water_035",
    "v3_urban_035",
    "v3_tree_036",
    "v3_low_vegetation_036",
    "v3_crop_036",
    "v3_barren_036",
    "v3_water_036",
    "v3_urban_036"
  ],
  expansion_v3_19: [
    "v3_tree_037",
    "v3_low_vegetation_037",
    "v3_crop_037",
    "v3_barren_037",
    "v3_water_037",
    "v3_urban_037",
    "v3_tree_038",
    "v3_low_vegetation_038",
    "v3_crop_038",
    "v3_barren_038",
    "v3_water_038",
    "v3_urban_038"
  ],
  expansion_v3_20: [
    "v3_tree_039",
    "v3_low_vegetation_039",
    "v3_crop_039",
    "v3_barren_039",
    "v3_water_039",
    "v3_urban_039",
    "v3_tree_040",
    "v3_low_vegetation_040",
    "v3_crop_040",
    "v3_barren_040",
    "v3_water_040",
    "v3_urban_040"
  ],
  expansion_v3_21: [
    "v3_tree_041",
    "v3_low_vegetation_041",
    "v3_crop_041",
    "v3_barren_041",
    "v3_water_041",
    "v3_urban_041",
    "v3_tree_042",
    "v3_low_vegetation_042",
    "v3_crop_042",
    "v3_barren_042",
    "v3_water_042",
    "v3_urban_042"
  ],
  expansion_v3_22: [
    "v3_tree_043",
    "v3_low_vegetation_043",
    "v3_crop_043",
    "v3_barren_043",
    "v3_water_043",
    "v3_urban_043",
    "v3_tree_044",
    "v3_low_vegetation_044",
    "v3_crop_044",
    "v3_barren_044",
    "v3_water_044",
    "v3_urban_044"
  ],
  expansion_v3_23: [
    "v3_tree_045",
    "v3_low_vegetation_045",
    "v3_crop_045",
    "v3_barren_045",
    "v3_water_045",
    "v3_urban_045",
    "v3_tree_046",
    "v3_low_vegetation_046",
    "v3_crop_046",
    "v3_barren_046",
    "v3_water_046",
    "v3_urban_046"
  ],
  expansion_v3_24: [
    "v3_tree_047",
    "v3_low_vegetation_047",
    "v3_crop_047",
    "v3_barren_047",
    "v3_water_047",
    "v3_urban_047",
    "v3_tree_048",
    "v3_low_vegetation_048",
    "v3_crop_048",
    "v3_barren_048",
    "v3_water_048",
    "v3_urban_048"
  ],
  expansion_v3_25: [
    "v3_tree_049",
    "v3_low_vegetation_049",
    "v3_crop_049",
    "v3_barren_049",
    "v3_water_049",
    "v3_urban_049",
    "v3_tree_050",
    "v3_low_vegetation_050",
    "v3_crop_050",
    "v3_barren_050",
    "v3_water_050",
    "v3_urban_050"
  ],
  expansion_v3_26: [
    "v3_tree_051",
    "v3_low_vegetation_051",
    "v3_crop_051",
    "v3_barren_051",
    "v3_water_051",
    "v3_urban_051",
    "v3_tree_052",
    "v3_low_vegetation_052",
    "v3_crop_052",
    "v3_barren_052",
    "v3_water_052",
    "v3_urban_052"
  ],
  expansion_v3_27: [
    "v3_tree_053",
    "v3_low_vegetation_053",
    "v3_crop_053",
    "v3_barren_053",
    "v3_water_053",
    "v3_urban_053",
    "v3_tree_054",
    "v3_low_vegetation_054",
    "v3_crop_054",
    "v3_barren_054",
    "v3_water_054",
    "v3_urban_054"
  ],
  expansion_v3_28: [
    "v3_tree_055",
    "v3_low_vegetation_055",
    "v3_crop_055",
    "v3_barren_055",
    "v3_water_055",
    "v3_urban_055",
    "v3_tree_056",
    "v3_low_vegetation_056",
    "v3_crop_056",
    "v3_barren_056",
    "v3_water_056",
    "v3_urban_056"
  ],
  expansion_v3_29: [
    "v3_tree_057",
    "v3_low_vegetation_057",
    "v3_crop_057",
    "v3_barren_057",
    "v3_water_057",
    "v3_urban_057",
    "v3_tree_058",
    "v3_low_vegetation_058",
    "v3_crop_058",
    "v3_barren_058",
    "v3_water_058",
    "v3_urban_058"
  ],
  expansion_v3_30: [
    "v3_tree_059",
    "v3_low_vegetation_059",
    "v3_crop_059",
    "v3_barren_059",
    "v3_water_059",
    "v3_urban_059",
    "v3_tree_060",
    "v3_low_vegetation_060",
    "v3_crop_060",
    "v3_barren_060",
    "v3_water_060",
    "v3_urban_060"
  ],
  // Batch especial para reintentar solo regiones V3 pendientes en data/raw/e0.
  expansion_v3_missing_final: [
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
  ]
};

var ACTIVE_BATCH = "expansion_v3_missing_final";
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
