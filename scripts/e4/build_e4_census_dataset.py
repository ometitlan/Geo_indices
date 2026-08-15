"""Build the local E4 chip -> census tract -> poverty dataset.

The script intentionally keeps all downloaded and generated data under
``data/``, which is ignored by Git. It uses 2022 TIGER/Line tract boundaries
and the 2018-2022 ACS 5-year B17001 table-based summary file.

Outputs
-------
data/processed/e4/chip_tract_crosswalk_2022.jsonl
    One spatial-assignment record per input chip.
data/processed/e4/tract_targets_acs2022.csv
    Poverty target and component margins of error for assigned tracts.
data/processed/e4/spatial_audit_2022.json
    Coverage and label-distribution diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

try:
    import rasterio
    from rasterio.warp import transform
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit("Falta rasterio. Instala el environment.yml del proyecto.") from exc

try:
    import shapefile
    import shapely
    from shapely.geometry import Point, Polygon, box, shape
    from shapely.strtree import STRtree
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "Faltan shapely/pyshp. Instala `pip install 'shapely>=2,<3' 'pyshp>=2.3,<3'`."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data/processed/e2/chips_e2_6class.jsonl"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data/raw/e4/census_2022"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/processed/e4"

TIGER_BASE = "https://www2.census.gov/geo/tiger/TIGER2022"
STATE_URL = f"{TIGER_BASE}/STATE/tl_2022_us_state.zip"
TRACT_URL = f"{TIGER_BASE}/TRACT/tl_2022_{{state_fips}}_tract.zip"
ACS_B17001_URL = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/2022/"
    "table-based-SF/data/5YRData/acsdt5y2022-b17001.dat"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Asocia chips E2 con tractos TIGER 2022 y pobreza ACS 2022."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--min-overlap",
        type=float,
        default=0.50,
        help="Fracción mínima del chip cubierta por el tracto asignado.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Vuelve a descargar archivos aunque ya existan localmente.",
    )
    parser.add_argument(
        "--max-chips",
        type=int,
        default=None,
        help="Límite opcional para una prueba rápida del pipeline.",
    )
    return parser.parse_args()


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def download(url: str, destination: Path, force: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"[reuse] {destination}")
        return

    partial = destination.with_suffix(destination.suffix + ".part")
    if force:
        partial.unlink(missing_ok=True)

    start = partial.stat().st_size if partial.exists() else 0
    headers = {
        "User-Agent": "Geo-indices-research/1.0 (public Census data)",
    }
    if start:
        headers["Range"] = f"bytes={start}-"

    print(f"[download] {url}")
    with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        append = start > 0 and response.status_code == 206
        if start and not append:
            start = 0
        mode = "ab" if append else "wb"
        expected = int(response.headers.get("content-length", "0")) + start
        written = start
        last_report = -1
        with partial.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if expected:
                    pct = int(100 * written / expected)
                    bucket = pct // 10
                    if bucket != last_report:
                        print(f"  {min(pct, 100):3d}% ({written / 1024**2:.1f} MiB)")
                        last_report = bucket
    partial.replace(destination)


def extract_archive(archive: Path, destination: Path, force: bool = False) -> None:
    marker = destination / ".complete"
    if marker.exists() and not force:
        return
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(destination)
    marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")


def read_manifest(path: Path, max_chips: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
            if max_chips is not None and len(records) >= max_chips:
                break
    if not records:
        raise RuntimeError(f"El manifest está vacío: {path}")
    return records


def find_shapefile(directory: Path, suffix: str) -> Path:
    matches = sorted(directory.glob(f"*{suffix}.shp"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Se esperaba un shapefile *{suffix}.shp en {directory}; encontrados: {matches}"
        )
    return matches[0]


def iter_shape_records(path: Path) -> Iterable[tuple[Any, dict[str, Any]]]:
    with shapefile.Reader(str(path), encoding="latin1") as reader:
        fields = [field[0] for field in reader.fields[1:]]
        for item in reader.iterShapeRecords():
            properties = dict(zip(fields, item.record))
            geometry = shape(item.shape.__geo_interface__)
            if not geometry.is_valid:
                geometry = geometry.buffer(0)
            yield geometry, properties


def projected_bounds_polygon(bounds: list[float], src_crs: Any) -> Polygon:
    left, bottom, right, top = map(float, bounds)
    xs = [left, right, right, left, left]
    ys = [bottom, bottom, top, top, bottom]
    lon, lat = transform(src_crs, "EPSG:4326", xs, ys)
    return Polygon(zip(lon, lat))


def raster_footprints(
    records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    rasters: dict[str, dict[str, Any]] = {}
    crs_by_path: dict[str, Any] = {}
    first_by_path: dict[str, dict[str, Any]] = {}
    for record in records:
        first_by_path.setdefault(record["naip_path"], record)

    for raw_path, sample in first_by_path.items():
        raster_path = resolve_project_path(Path(raw_path))
        if not raster_path.exists():
            raise FileNotFoundError(f"No existe el GeoTIFF del manifest: {raster_path}")
        with rasterio.open(raster_path) as dataset:
            if dataset.crs is None:
                raise RuntimeError(f"GeoTIFF sin CRS: {raster_path}")
            footprint = projected_bounds_polygon(list(dataset.bounds), dataset.crs)
            crs_by_path[raw_path] = dataset.crs
            rasters[raw_path] = {
                "region": sample["region"],
                "path": raw_path,
                "crs": dataset.crs.to_string(),
                "bounds_wgs84": list(footprint.bounds),
                "geometry": footprint,
            }
    return rasters, crs_by_path


def state_inventory(
    raster_info: dict[str, dict[str, Any]], state_shapefile: Path
) -> tuple[dict[str, list[str]], dict[str, dict[str, str]]]:
    geometries: list[Any] = []
    properties: list[dict[str, Any]] = []
    for geometry, attrs in iter_shape_records(state_shapefile):
        geometries.append(geometry)
        properties.append(attrs)
    tree = STRtree(geometries)

    raster_states: dict[str, list[str]] = {}
    states: dict[str, dict[str, str]] = {}
    for raster_path, info in raster_info.items():
        footprint = info["geometry"]
        candidates: list[str] = []
        for index in tree.query(footprint, predicate="intersects"):
            attrs = properties[int(index)]
            fips = str(attrs["STATEFP"]).zfill(2)
            candidates.append(fips)
            states[fips] = {
                "state_fips": fips,
                "state_abbr": str(attrs.get("STUSPS", "")),
                "state_name": str(attrs.get("NAME", "")),
            }
        if not candidates:
            center = Point(footprint.centroid)
            for index in tree.query(center, predicate="intersects"):
                attrs = properties[int(index)]
                fips = str(attrs["STATEFP"]).zfill(2)
                candidates.append(fips)
                states[fips] = {
                    "state_fips": fips,
                    "state_abbr": str(attrs.get("STUSPS", "")),
                    "state_name": str(attrs.get("NAME", "")),
                }
        raster_states[raster_path] = sorted(set(candidates))
    return raster_states, states


def load_tract_index(
    tract_directories: dict[str, Path],
) -> tuple[STRtree, list[Any], list[dict[str, str]]]:
    geometries: list[Any] = []
    attributes: list[dict[str, str]] = []
    for state_fips, directory in sorted(tract_directories.items()):
        shp = find_shapefile(directory, "_tract")
        count_before = len(geometries)
        for geometry, attrs in iter_shape_records(shp):
            geoid = str(attrs.get("GEOID", ""))
            if not geoid:
                continue
            geometries.append(geometry)
            attributes.append(
                {
                    "tract_geoid": geoid,
                    "state_fips": state_fips,
                    "county_fips": geoid[2:5],
                    "tract_code": geoid[5:],
                    "tract_name": str(attrs.get("NAMELSAD", attrs.get("NAME", ""))),
                }
            )
        print(f"[tracts] state={state_fips} count={len(geometries) - count_before}")
    return STRtree(geometries), geometries, attributes


def assign_chips(
    records: list[dict[str, Any]],
    crs_by_path: dict[str, Any],
    tract_tree: STRtree,
    tract_geometries: list[Any],
    tract_attributes: list[dict[str, str]],
    min_overlap: float,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    assignments: list[dict[str, Any]] = []
    used_tracts: dict[str, dict[str, str]] = {}

    for number, record in enumerate(records, start=1):
        raw_path = record["naip_path"]
        chip_polygon = projected_bounds_polygon(record["bounds"], crs_by_path[raw_path])
        chip_area = chip_polygon.area
        overlaps: list[tuple[float, int]] = []
        for index in tract_tree.query(chip_polygon, predicate="intersects"):
            index = int(index)
            area = chip_polygon.intersection(tract_geometries[index]).area
            if area > 0:
                overlaps.append((area / chip_area, index))
        overlaps.sort(reverse=True)

        if overlaps:
            best_ratio, best_index = overlaps[0]
            second_ratio = overlaps[1][0] if len(overlaps) > 1 else 0.0
            attrs = tract_attributes[best_index]
            status = "assigned" if best_ratio >= min_overlap else "ambiguous"
            tract_geoid = attrs["tract_geoid"] if status == "assigned" else ""
            if tract_geoid:
                used_tracts[tract_geoid] = attrs
        else:
            best_ratio = 0.0
            second_ratio = 0.0
            attrs = {
                "state_fips": "",
                "county_fips": "",
                "tract_code": "",
                "tract_name": "",
            }
            status = "no_intersection"
            tract_geoid = ""

        assignments.append(
            {
                "sample_id": record["sample_id"],
                "source_region_id": record["region"],
                "naip_path": raw_path,
                "row": record.get("row"),
                "col": record.get("col"),
                "bounds_source_crs": record["bounds"],
                "tract_geoid": tract_geoid,
                "state_fips": attrs["state_fips"] if tract_geoid else "",
                "county_fips": attrs["county_fips"] if tract_geoid else "",
                "tract_code": attrs["tract_code"] if tract_geoid else "",
                "overlap_ratio": round(best_ratio, 8),
                "second_overlap_ratio": round(second_ratio, 8),
                "assignment_status": status,
            }
        )
        if number % 2500 == 0 or number == len(records):
            print(f"[join] {number}/{len(records)} chips")
    return assignments, used_tracts


def parse_number(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def read_acs_targets(
    path: Path, used_tracts: dict[str, dict[str, str]]
) -> dict[str, dict[str, Any]]:
    targets: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        required = {
            "GEO_ID",
            "B17001_E001",
            "B17001_M001",
            "B17001_E002",
            "B17001_M002",
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"Columnas ACS faltantes: {sorted(missing)}")
        for row in reader:
            geo_id = row["GEO_ID"]
            if not geo_id.startswith("1400000US"):
                continue
            geoid = geo_id.removeprefix("1400000US")
            if geoid not in used_tracts:
                continue
            universe = parse_number(row["B17001_E001"])
            below = parse_number(row["B17001_E002"])
            universe_moe = parse_number(row["B17001_M001"])
            below_moe = parse_number(row["B17001_M002"])
            valid = universe is not None and universe > 0 and below is not None
            poverty_rate = below / universe if valid else None
            attrs = used_tracts[geoid]
            targets[geoid] = {
                "tract_geoid": geoid,
                "state_fips": attrs["state_fips"],
                "county_fips": attrs["county_fips"],
                "tract_code": attrs["tract_code"],
                "tract_name": attrs["tract_name"],
                "poverty_rate": poverty_rate,
                "poverty_population": below,
                "poverty_population_moe": below_moe,
                "universe_population": universe,
                "universe_population_moe": universe_moe,
                "target_status": "valid" if valid else "invalid_universe",
                "source": "ACS 2022 5-year B17001",
            }
    return targets


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_targets(path: Path, targets: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tract_geoid",
        "state_fips",
        "county_fips",
        "tract_code",
        "tract_name",
        "poverty_rate",
        "poverty_population",
        "poverty_population_moe",
        "universe_population",
        "universe_population_moe",
        "target_status",
        "source",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(targets[key] for key in sorted(targets))


def quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "q25": None, "median": None, "q75": None, "max": None}
    ordered = sorted(values)

    def at(fraction: float) -> float:
        position = fraction * (len(ordered) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        "min": ordered[0],
        "q25": at(0.25),
        "median": at(0.50),
        "q75": at(0.75),
        "max": ordered[-1],
    }


def build_audit(
    assignments: list[dict[str, Any]],
    targets: dict[str, dict[str, Any]],
    states: dict[str, dict[str, str]],
    manifest: Path,
    min_overlap: float,
) -> dict[str, Any]:
    status = Counter(row["assignment_status"] for row in assignments)
    chips_per_tract = Counter(
        row["tract_geoid"] for row in assignments if row["tract_geoid"]
    )
    valid_geoids = {
        geoid for geoid, row in targets.items() if row["target_status"] == "valid"
    }
    valid_rates = [
        float(targets[geoid]["poverty_rate"])
        for geoid in valid_geoids
        if targets[geoid]["poverty_rate"] is not None
    ]
    valid_chip_count = sum(chips_per_tract[geoid] for geoid in valid_geoids)
    counts = list(chips_per_tract.values())
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest),
        "sources": {
            "tiger": "2022 TIGER/Line census tracts",
            "acs": "2018-2022 ACS 5-year table B17001",
        },
        "assignment": {
            "method": "maximum chip-polygon overlap in EPSG:4326",
            "min_overlap": min_overlap,
            "total_chips": len(assignments),
            "status_counts": dict(sorted(status.items())),
            "assigned_fraction": status.get("assigned", 0) / len(assignments),
        },
        "coverage": {
            "states_intersected": len(states),
            "states": [states[key] for key in sorted(states)],
            "assigned_tracts": len(chips_per_tract),
            "tracts_with_valid_target": len(valid_geoids),
            "chips_with_valid_target": valid_chip_count,
            "chips_per_assigned_tract": quantiles([float(value) for value in counts]),
        },
        "target": {
            "name": "poverty_rate",
            "formula": "B17001_E002 / B17001_E001",
            "valid_tracts": len(valid_rates),
            "distribution": quantiles(valid_rates),
            "mean": statistics.fmean(valid_rates) if valid_rates else None,
            "population_standard_deviation": (
                statistics.pstdev(valid_rates) if len(valid_rates) > 1 else None
            ),
        },
        "warning": (
            "The current AOIs were selected for land-cover purity, not socioeconomic "
            "representativeness. Treat this dataset as a feasibility pilot."
        ),
        "software": {
            "python": sys.version.split()[0],
            "rasterio": rasterio.__version__,
            "shapely": shapely.__version__,
            "pyshp": shapefile.__version__,
        },
    }


def main() -> None:
    args = parse_args()
    if not 0 < args.min_overlap <= 1:
        raise SystemExit("--min-overlap debe estar en (0, 1].")

    manifest = resolve_project_path(args.manifest)
    raw_dir = resolve_project_path(args.raw_dir)
    output_dir = resolve_project_path(args.output_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[manifest] {manifest}")
    records = read_manifest(manifest, args.max_chips)
    print(f"[manifest] chips={len(records)}")

    state_zip = raw_dir / "tiger" / "tl_2022_us_state.zip"
    state_dir = raw_dir / "tiger" / "state"
    download(STATE_URL, state_zip, args.force_download)
    extract_archive(state_zip, state_dir, args.force_download)

    raster_info, crs_by_path = raster_footprints(records)
    state_shp = find_shapefile(state_dir, "_state")
    raster_states, states = state_inventory(raster_info, state_shp)
    missing_state = [path for path, values in raster_states.items() if not values]
    if missing_state:
        raise RuntimeError(f"GeoTIFF sin estado TIGER asociado: {missing_state[:5]}")
    print(
        "[states] "
        + ", ".join(
            f"{key}:{states[key]['state_abbr']}" for key in sorted(states)
        )
    )

    inventory = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest),
        "chips": len(records),
        "rasters": len(raster_info),
        "states": [states[key] for key in sorted(states)],
        "raster_states": raster_states,
    }
    (output_dir / "source_inventory_2022.json").write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    tract_directories: dict[str, Path] = {}
    for state_fips in sorted(states):
        archive = raw_dir / "tiger" / "tract" / f"tl_2022_{state_fips}_tract.zip"
        directory = raw_dir / "tiger" / "tract" / state_fips
        download(TRACT_URL.format(state_fips=state_fips), archive, args.force_download)
        extract_archive(archive, directory, args.force_download)
        tract_directories[state_fips] = directory

    acs_path = raw_dir / "acs" / "acsdt5y2022-b17001.dat"
    download(ACS_B17001_URL, acs_path, args.force_download)

    tract_tree, tract_geometries, tract_attributes = load_tract_index(tract_directories)
    assignments, used_tracts = assign_chips(
        records=records,
        crs_by_path=crs_by_path,
        tract_tree=tract_tree,
        tract_geometries=tract_geometries,
        tract_attributes=tract_attributes,
        min_overlap=args.min_overlap,
    )
    targets = read_acs_targets(acs_path, used_tracts)

    crosswalk_path = output_dir / "chip_tract_crosswalk_2022.jsonl"
    targets_path = output_dir / "tract_targets_acs2022.csv"
    audit_path = output_dir / "spatial_audit_2022.json"
    write_jsonl(crosswalk_path, assignments)
    write_targets(targets_path, targets)
    audit = build_audit(assignments, targets, states, manifest, args.min_overlap)
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"[output] {crosswalk_path}")
    print(f"[output] {targets_path}")
    print(f"[output] {audit_path}")
    print(json.dumps(audit["assignment"], indent=2, ensure_ascii=False))
    print(json.dumps(audit["coverage"], indent=2, ensure_ascii=False))
    print(json.dumps(audit["target"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
