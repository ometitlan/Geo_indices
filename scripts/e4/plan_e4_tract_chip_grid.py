"""Plan spatially distributed, non-overlapping NAIP chips for every E4 tract.

The output contains coordinates only; it does not download imagery. Candidate
windows are generated in EPSG:5070 so distances and areas are measured in
meters. Existing E2 splits are retained only as ``legacy_split`` metadata.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from rasterio.warp import transform, transform_geom
import shapefile
from shapely.geometry import box, mapping, shape
from shapely.prepared import prep


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACTS = PROJECT_ROOT / "data/processed/e4/model_tracts_acs2022_grouped.csv"
DEFAULT_TIGER_DIR = PROJECT_ROOT / "data/raw/e4/census_2022/tiger/tract"
DEFAULT_MANIFEST = PROJECT_ROOT / "data/processed/e4/tract_chip_grid_plan_200.jsonl"
DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "data/processed/e4/tract_chip_grid_plan_200.csv"
DEFAULT_AUDIT_JSON = PROJECT_ROOT / "data/processed/e4/tract_chip_grid_plan_200_audit.json"
AREA_CRS = "EPSG:5070"


def resolve(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def quantiles(values: Iterable[float]) -> Dict[str, float]:
    series = pd.Series(list(values), dtype="float64")
    return {
        "min": float(series.min()),
        "q10": float(series.quantile(0.10)),
        "q25": float(series.quantile(0.25)),
        "median": float(series.quantile(0.50)),
        "q75": float(series.quantile(0.75)),
        "q90": float(series.quantile(0.90)),
        "max": float(series.max()),
    }


def load_tract_geometries(tract_table: pd.DataFrame, tiger_dir: Path):
    wanted = set(tract_table["tract_geoid"].astype(str))
    by_geoid = {}
    for state_fips in sorted(tract_table["state_fips"].astype(str).str.zfill(2).unique()):
        path = tiger_dir / state_fips / f"tl_2022_{state_fips}_tract.shp"
        if not path.exists():
            raise FileNotFoundError(path)
        reader = shapefile.Reader(str(path))
        fields = [field[0] for field in reader.fields[1:]]
        if "GEOID" not in fields:
            raise ValueError(f"GEOID ausente en {path}")
        geoid_index = fields.index("GEOID")
        found = 0
        for record in reader.iterShapeRecords():
            geoid = str(record.record[geoid_index])
            if geoid not in wanted:
                continue
            geometry = shape(record.shape.__geo_interface__)
            projected = shape(
                transform_geom("EPSG:4269", AREA_CRS, mapping(geometry), precision=3)
            )
            if not projected.is_valid:
                projected = projected.buffer(0)
            if projected.is_empty or projected.area <= 0:
                raise ValueError(f"Geometria invalida para {geoid}")
            by_geoid[geoid] = projected
            found += 1
        print(f"[tracts] state={state_fips} selected={found}", flush=True)
    missing = wanted.difference(by_geoid)
    if missing:
        raise ValueError(f"Faltan {len(missing)} tractos; primero: {sorted(missing)[0]}")
    return by_geoid


def phase_candidates(
    geometry,
    spacing: float,
    chip_size: float,
    min_inside: float,
    phase_x: float,
    phase_y: float,
) -> List[Tuple[float, float, float]]:
    half = chip_size / 2.0
    min_x, min_y, max_x, max_y = geometry.bounds
    first_x = min_x + half + phase_x * spacing
    first_y = min_y + half + phase_y * spacing
    xs = np.arange(first_x, max_x - half + 1e-6, spacing)
    ys = np.arange(first_y, max_y - half + 1e-6, spacing)
    prepared = prep(geometry)
    chip_area = chip_size * chip_size
    candidates: List[Tuple[float, float, float]] = []
    for y in ys:
        for x in xs:
            window = box(x - half, y - half, x + half, y + half)
            if prepared.contains(window):
                ratio = 1.0
            elif prepared.intersects(window):
                ratio = float(geometry.intersection(window).area / chip_area)
            else:
                continue
            if ratio >= min_inside:
                candidates.append((float(x), float(y), ratio))
    return candidates


def best_grid_candidates(
    geometry,
    target: int,
    chip_size: float,
    min_inside: float,
) -> Tuple[List[Tuple[float, float, float]], float]:
    # Oversample modestly, then choose a space-filling subset. Spacing never
    # falls below chip_size, so windows within one phase do not overlap.
    spacing = max(chip_size, math.sqrt(float(geometry.area) / (target * 1.6)))
    best: List[Tuple[float, float, float]] = []
    best_spacing = spacing
    while True:
        phase_best: List[Tuple[float, float, float]] = []
        for phase_x, phase_y in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
            candidates = phase_candidates(
                geometry, spacing, chip_size, min_inside, phase_x, phase_y
            )
            if len(candidates) > len(phase_best):
                phase_best = candidates
        if len(phase_best) > len(best):
            best = phase_best
            best_spacing = spacing
        if len(best) >= target or spacing <= chip_size + 1e-6:
            break
        next_spacing = max(chip_size, spacing * 0.78)
        if abs(next_spacing - spacing) < 1e-6:
            break
        spacing = next_spacing
    return best, best_spacing


def space_filling_subset(
    candidates: List[Tuple[float, float, float]],
    target: int,
    geometry,
) -> List[Tuple[float, float, float]]:
    if len(candidates) <= target:
        return sorted(candidates, key=lambda value: (value[1], value[0]))
    coordinates = np.asarray([(value[0], value[1]) for value in candidates])
    center = np.asarray([geometry.centroid.x, geometry.centroid.y])
    first = int(np.argmin(np.sum((coordinates - center) ** 2, axis=1)))
    selected = [first]
    minimum_distance = np.sum((coordinates - coordinates[first]) ** 2, axis=1)
    minimum_distance[first] = -1.0
    for _ in range(1, target):
        next_index = int(np.argmax(minimum_distance))
        selected.append(next_index)
        distance = np.sum((coordinates - coordinates[next_index]) ** 2, axis=1)
        minimum_distance = np.minimum(minimum_distance, distance)
        minimum_distance[selected] = -1.0
    return [candidates[index] for index in selected]


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Planea hasta 200 chips espaciales distintos por tracto E4."
    )
    parser.add_argument("--tracts", type=Path, default=DEFAULT_TRACTS)
    parser.add_argument("--tiger-dir", type=Path, default=DEFAULT_TIGER_DIR)
    parser.add_argument("--output-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--output-audit", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument("--target-chips", type=int, default=200)
    parser.add_argument("--chip-size-m", type=float, default=224.0)
    parser.add_argument("--min-inside-ratio", type=float, default=0.90)
    args = parser.parse_args()

    if args.target_chips < 1 or args.chip_size_m <= 0:
        raise ValueError("target-chips y chip-size-m deben ser positivos")
    if not 0 < args.min_inside_ratio <= 1:
        raise ValueError("min-inside-ratio debe estar en (0,1]")
    tract_path = resolve(args.tracts)
    tiger_dir = resolve(args.tiger_dir)
    output_manifest = resolve(args.output_manifest)
    output_summary = resolve(args.output_summary)
    output_audit = resolve(args.output_audit)
    tracts = pd.read_csv(
        tract_path,
        dtype={"tract_geoid": str, "state_fips": str, "county_fips": str},
    )
    if tracts["tract_geoid"].duplicated().any():
        raise ValueError("La tabla contiene tractos duplicados")
    geometries = load_tract_geometries(tracts, tiger_dir)

    manifest_rows: List[Dict] = []
    summaries: List[Dict] = []
    for number, tract in enumerate(tracts.itertuples(index=False), start=1):
        geoid = str(tract.tract_geoid)
        geometry = geometries[geoid]
        candidates, spacing = best_grid_candidates(
            geometry,
            target=args.target_chips,
            chip_size=args.chip_size_m,
            min_inside=args.min_inside_ratio,
        )
        selected = space_filling_subset(candidates, args.target_chips, geometry)
        xs = [value[0] for value in selected]
        ys = [value[1] for value in selected]
        longitudes, latitudes = transform(AREA_CRS, "EPSG:4326", xs, ys) if selected else ([], [])
        for index, ((x, y, inside_ratio), longitude, latitude) in enumerate(
            zip(selected, longitudes, latitudes), start=1
        ):
            half = args.chip_size_m / 2.0
            manifest_rows.append(
                {
                    "sample_id": f"e4_grid_{geoid}_{index:03d}",
                    "tract_geoid": geoid,
                    "legacy_split": str(tract.split),
                    "state_fips": str(tract.state_fips).zfill(2),
                    "county_fips": str(tract.county_fips).zfill(3),
                    "poverty_rate": float(tract.poverty_rate),
                    "universe_population": float(tract.universe_population),
                    "grid_rank": index,
                    "center_x_5070": x,
                    "center_y_5070": y,
                    "center_longitude": float(longitude),
                    "center_latitude": float(latitude),
                    "bounds_5070": [x - half, y - half, x + half, y + half],
                    "chip_size_m": float(args.chip_size_m),
                    "tract_inside_ratio": inside_ratio,
                    "imagery_status": "planned",
                }
            )
        planned = len(selected)
        nominal_sampled_area = planned * args.chip_size_m**2
        status = "target_met" if planned == args.target_chips else (
            "geometry_limited" if planned > 0 else "no_valid_window"
        )
        summaries.append(
            {
                "tract_geoid": geoid,
                "legacy_split": str(tract.split),
                "state_fips": str(tract.state_fips).zfill(2),
                "county_fips": str(tract.county_fips).zfill(3),
                "poverty_rate": float(tract.poverty_rate),
                "tract_area_km2": float(geometry.area / 1_000_000.0),
                "target_chip_count": int(args.target_chips),
                "planned_chip_count": planned,
                "valid_grid_candidates": len(candidates),
                "grid_spacing_m": spacing,
                "min_inside_ratio_observed": (
                    min(value[2] for value in selected) if selected else None
                ),
                "nominal_sampled_area_fraction": min(
                    1.0, nominal_sampled_area / float(geometry.area)
                ),
                "planning_status": status,
            }
        )
        if number % 50 == 0 or number == len(tracts):
            print(
                f"[plan] {number}/{len(tracts)} chips={len(manifest_rows)}",
                flush=True,
            )

    summary = pd.DataFrame(summaries).sort_values(["legacy_split", "tract_geoid"])
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_summary, index=False)
    write_jsonl(output_manifest, manifest_rows)
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "adaptive equal-area grid plus deterministic farthest-point subset",
        "area_crs": AREA_CRS,
        "source_tracts": str(tract_path.relative_to(PROJECT_ROOT)),
        "legacy_split_note": (
            "Retained for traceability only. Rebuild a geographic split after imagery acquisition."
        ),
        "criteria": {
            "target_chips_per_tract": args.target_chips,
            "chip_size_m": args.chip_size_m,
            "min_inside_ratio": args.min_inside_ratio,
            "non_overlap": True,
        },
        "tracts": int(len(summary)),
        "planned_chips": int(summary["planned_chip_count"].sum()),
        "planning_status_counts": {
            key: int(value)
            for key, value in summary["planning_status"].value_counts().sort_index().to_dict().items()
        },
        "planned_chips_per_tract": quantiles(summary["planned_chip_count"]),
        "nominal_sampled_area_fraction": quantiles(summary["nominal_sampled_area_fraction"]),
        "by_legacy_split": {
            split: {
                "tracts": int(len(group)),
                "planned_chips": int(group["planned_chip_count"].sum()),
                "planning_status_counts": {
                    key: int(value)
                    for key, value in group["planning_status"].value_counts().sort_index().to_dict().items()
                },
            }
            for split, group in summary.groupby("legacy_split")
        },
    }
    output_audit.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"manifest: {output_manifest}")
    print(f"summary: {output_summary}")
    print(f"audit: {output_audit}")


if __name__ == "__main__":
    main()
