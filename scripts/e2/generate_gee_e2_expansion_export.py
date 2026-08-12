"""Generate a Google Earth Engine export script from an E2 region catalog."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "e2" / "e2_expansion_regions_v2.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "scripts" / "gee" / "e2_export_expansion_regions.js"
CLASS_ORDER = ["tree", "low_vegetation", "crop", "barren", "water", "urban"]


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def js_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def utm_crs_from_bbox(bbox: List[float]) -> str:
    lon = (float(bbox[0]) + float(bbox[2])) / 2.0
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    return f"EPSG:326{zone:02d}"


def validate_regions(regions: List[Dict]) -> None:
    seen = set()
    for region in regions:
        key = region.get("key")
        if not key:
            raise ValueError("Cada region requiere key")
        if key in seen:
            raise ValueError(f"Region duplicada: {key}")
        seen.add(key)
        target_class = region.get("target_class")
        if target_class not in CLASS_ORDER:
            raise ValueError(
                f"{key}: target_class invalida {target_class!r}; "
                f"esperado una de {CLASS_ORDER}"
            )
        bbox = region.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"{key}: bbox debe ser [xmin, ymin, xmax, ymax]")
        xmin, ymin, xmax, ymax = map(float, bbox)
        if not xmin < xmax or not ymin < ymax:
            raise ValueError(f"{key}: bbox invalida {bbox}")
        if not -125.5 <= xmin <= -66.0 or not -125.5 <= xmax <= -66.0:
            raise ValueError(f"{key}: bbox fuera del rango esperado de CONUS")
        if not 24.0 <= ymin <= 49.5 or not 24.0 <= ymax <= 49.5:
            raise ValueError(f"{key}: bbox fuera del rango esperado de CONUS")


def build_balanced_batches(regions: List[Dict], batch_size: int) -> List[List[Dict]]:
    grouped = defaultdict(deque)
    for region in regions:
        grouped[region["target_class"]].append(region)

    batches: List[List[Dict]] = []
    current: List[Dict] = []
    remaining = sum(len(queue) for queue in grouped.values())
    while remaining:
        progressed = False
        for class_name in CLASS_ORDER:
            if not grouped[class_name]:
                continue
            current.append(grouped[class_name].popleft())
            remaining -= 1
            progressed = True
            if len(current) == batch_size:
                batches.append(current)
                current = []
        if not progressed:
            break
    if current:
        batches.append(current)
    return batches


def region_to_js(region: Dict) -> str:
    bbox = [float(value) for value in region["bbox"]]
    crs = region.get("crs") or utm_crs_from_bbox(bbox)
    notes = region.get("notes", "")
    label = region.get("label", region["key"])
    subtype = region.get("visual_subtype", "")
    return "\n".join(
        [
            f"  {region['key']}: {{",
            f"    label: {js_string(label)},",
            (
                "    aoi: ee.Geometry.Rectangle(["
                + ", ".join(f"{value:.5f}" for value in bbox)
                + "]),"
            ),
            f"    crs: {js_string(crs)},",
            f"    targetClass: {js_string(region['target_class'])},",
            f"    visualSubtype: {js_string(subtype)},",
            f"    priority: {int(region.get('priority', 2))},",
            f"    notes: {js_string(notes)}",
            "  }",
        ]
    )


def batch_to_js(name: str, regions: Iterable[Dict]) -> str:
    keys = [region["key"] for region in regions]
    body = ",\n".join(f"    {js_string(key)}" for key in keys)
    return f"  {name}: [\n{body}\n  ]"


def generate_script(payload: Dict, source_config: str) -> str:
    regions = payload["regions"]
    validate_regions(regions)
    batch_size = int(payload.get("batch_size", 12))
    batches = build_balanced_batches(regions, batch_size)
    batch_prefix = payload.get("batch_prefix", "expansion_v2")
    batch_names = [
        f"{batch_prefix}_{index:02d}" for index in range(1, len(batches) + 1)
    ]

    region_blocks = ",\n".join(region_to_js(region) for region in regions)
    batch_blocks = ",\n".join(
        batch_to_js(name, batch)
        for name, batch in zip(batch_names, batches)
    )
    default_batch = batch_names[0]
    drive_folder = payload.get("drive_folder", "HACK_E2_EXPANSION_RAW")

    return f"""/*
 * E2 - Exportar expansion NAIP + NLCD raw desde catalogo JSON
 * ===========================================================
 *
 * Generado por:
 *   python scripts/e2/generate_gee_e2_expansion_export.py
 *
 * Fuente:
 *   {source_config}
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

var DRIVE_FOLDER = {js_string(drive_folder)};

// Para E2, NAIP + NLCD raw es suficiente. NLCD4 solo se exporta si quieres
// una capa rapida de inspeccion compatible con los pilotos E0/E1.
var EXPORT_NAIP = true;
var EXPORT_NLCD4 = false;
var EXPORT_NLCD_RAW = true;

var REGIONS = {{
{region_blocks}
}};

var REGION_GROUPS = {{
{batch_blocks}
}};

var ACTIVE_BATCH = {js_string(default_batch)};
var EXPORT_REGION_KEYS = REGION_GROUPS[ACTIVE_BATCH];

if (!EXPORT_REGION_KEYS) {{
  throw new Error('ACTIVE_BATCH no existe: ' + ACTIVE_BATCH);
}}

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

function buildNaip(regionKey, aoi) {{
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
}}

function buildNlcdRaw(aoi) {{
  return ee.Image('USGS/NLCD_RELEASES/2021_REL/NLCD/2021')
    .select('landcover')
    .rename('nlcd_code')
    .clip(aoi)
    .toByte();
}}

function buildNlcd4(aoi) {{
  return buildNlcdRaw(aoi)
    .remap(NLCD4_FROM, NLCD4_TO, 255)
    .rename('class')
    .toByte();
}}

function buildNlcd6(aoi) {{
  return buildNlcdRaw(aoi)
    .remap(NLCD6_FROM, NLCD6_TO, 255)
    .rename('class6')
    .toByte();
}}

function addClassStats(regionKey, aoi) {{
  var nlcd6 = buildNlcd6(aoi);
  var indicators = nlcd6.eq(0).rename('tree')
    .addBands(nlcd6.eq(1).rename('low_vegetation'))
    .addBands(nlcd6.eq(2).rename('crop'))
    .addBands(nlcd6.eq(3).rename('barren'))
    .addBands(nlcd6.eq(4).rename('water'))
    .addBands(nlcd6.eq(5).rename('urban'));

  var stats = indicators.reduceRegion({{
    reducer: ee.Reducer.mean(),
    geometry: aoi,
    scale: 30,
    maxPixels: 1e9
  }});

  var rawStats = buildNlcdRaw(aoi).reduceRegion({{
    reducer: ee.Reducer.frequencyHistogram(),
    geometry: aoi,
    scale: 30,
    maxPixels: 1e9
  }});

  print('E2 6-class proportions - ' + regionKey, stats);
  print('NLCD raw histogram - ' + regionKey, rawStats);
}}

function exportRegion(regionKey) {{
  var region = REGIONS[regionKey];
  var aoi = region.aoi;

  print('==============================');
  print('Region:', regionKey, region.label);
  print('Target class:', region.targetClass);
  print('Visual subtype:', region.visualSubtype);
  print('Notes:', region.notes);
  print('CRS:', region.crs);

  Map.addLayer(aoi, {{color: 'red'}}, regionKey + ' AOI', false);
  addClassStats(regionKey, aoi);

  if (EXPORT_NAIP) {{
    var naip = buildNaip(regionKey, aoi);
    Map.addLayer(
      naip,
      {{bands: ['R', 'G', 'B'], min: 0, max: 255}},
      regionKey + ' NAIP RGB',
      false
    );

    Export.image.toDrive({{
      image: naip,
      description: 'e0_' + regionKey + '_naip',
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'e0_' + regionKey + '_naip',
      region: aoi,
      scale: 1,
      crs: region.crs,
      maxPixels: 1e13
    }});
  }}

  if (EXPORT_NLCD_RAW) {{
    var nlcdRaw = buildNlcdRaw(aoi);
    Map.addLayer(nlcdRaw, {{}}, regionKey + ' NLCD raw codes', false);

    Export.image.toDrive({{
      image: nlcdRaw,
      description: 'e0_' + regionKey + '_nlcd_raw',
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'e0_' + regionKey + '_nlcd_raw',
      region: aoi,
      scale: 30,
      crs: region.crs,
      maxPixels: 1e13
    }});
  }}

  if (EXPORT_NLCD4) {{
    var nlcd4 = buildNlcd4(aoi);
    Map.addLayer(
      nlcd4,
      {{min: 0, max: 3, palette: PALETTE4}},
      regionKey + ' NLCD 4 classes',
      false
    );

    Export.image.toDrive({{
      image: nlcd4,
      description: 'e0_' + regionKey + '_nlcd',
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'e0_' + regionKey + '_nlcd',
      region: aoi,
      scale: 30,
      crs: region.crs,
      maxPixels: 1e13
    }});
  }}
}}

Map.setCenter(-98, 39, 4);
print('Active batch:', ACTIVE_BATCH);
print('Regions in batch:', EXPORT_REGION_KEYS);
print('Drive folder:', DRIVE_FOLDER);

for (var i = 0; i < EXPORT_REGION_KEYS.length; i++) {{
  exportRegion(EXPORT_REGION_KEYS[i]);
}}

print('Tareas creadas. Ejecuta cada Export en Tasks.');
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate scripts/gee/e2_export_expansion_regions.js"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    config = args.config.expanduser().resolve()
    output = args.output.expanduser().resolve()
    payload = load_json(config)
    try:
        source_config = str(config.relative_to(PROJECT_ROOT))
    except ValueError:
        source_config = str(config)
    source_config = source_config.replace("\\", "/")
    script = generate_script(payload, source_config)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(script, encoding="utf-8")
    print(f"OK generated {output}")


if __name__ == "__main__":
    main()
