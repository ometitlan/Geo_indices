"""Match the planned E4 tract chips to NAIP COGs in Planetary Computer STAC.

One acquisition year is selected per tract. The selected year maximizes full
window coverage; ties prefer the latest year. This stage downloads metadata
only, not imagery, and caches STAC responses locally for safe resumption.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping, shape
from shapely.strtree import STRtree
from urllib3.util.retry import Retry


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = PROJECT_ROOT / "data/processed/e4/tract_chip_grid_plan_200.jsonl"
DEFAULT_CACHE = PROJECT_ROOT / "data/raw/e4/naip_stac_2017_2022"
DEFAULT_MANIFEST = PROJECT_ROOT / "data/processed/e4/tract_chip_naip_inventory_2017_2022.jsonl"
DEFAULT_SUMMARY = PROJECT_ROOT / "data/processed/e4/tract_chip_naip_inventory_2017_2022.csv"
DEFAULT_AUDIT = PROJECT_ROOT / "data/processed/e4/tract_chip_naip_inventory_2017_2022_audit.json"
STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
AREA_CRS = "EPSG:5070"
THREAD_LOCAL = threading.local()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def session() -> requests.Session:
    value = getattr(THREAD_LOCAL, "session", None)
    if value is None:
        value = requests.Session()
        retry = Retry(
            total=5,
            connect=5,
            read=5,
            backoff_factor=0.8,
            status_forcelist=(403, 429, 500, 502, 503, 504),
            allowed_methods=("GET", "POST"),
            respect_retry_after_header=True,
        )
        value.mount("https://", HTTPAdapter(max_retries=retry))
        value.headers.update({"User-Agent": "Geo-indices-E4-research/1.0"})
        THREAD_LOCAL.session = value
    return value


def read_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"JSONL vacio: {path}")
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def stac_pages(payload: Dict) -> List[Dict]:
    features: List[Dict] = []
    url = STAC_SEARCH
    method = "POST"
    body = payload
    while url:
        response = session().request(
            method,
            url,
            json=body if method == "POST" else None,
            timeout=60,
        )
        response.raise_for_status()
        page = response.json()
        features.extend(page.get("features", []))
        next_link = next(
            (link for link in page.get("links", []) if link.get("rel") == "next"),
            None,
        )
        if next_link is None:
            break
        url = next_link["href"]
        method = str(next_link.get("method", "GET")).upper()
        body = next_link.get("body")
    return features


def query_tract(
    geoid: str,
    rows: List[Dict],
    cache_dir: Path,
    start_year: int,
    end_year: int,
    force: bool,
) -> Tuple[str, List[Dict], bool]:
    cache_path = cache_dir / f"{geoid}.json"
    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return geoid, cached["features"], True
    longitudes = [float(row["center_longitude"]) for row in rows]
    latitudes = [float(row["center_latitude"]) for row in rows]
    margin = 0.004
    payload = {
        "collections": ["naip"],
        "bbox": [
            min(longitudes) - margin,
            min(latitudes) - margin,
            max(longitudes) + margin,
            max(latitudes) + margin,
        ],
        "datetime": (
            f"{start_year}-01-01T00:00:00Z/{end_year}-12-31T23:59:59Z"
        ),
        "limit": 1000,
    }
    features = stac_pages(payload)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "tract_geoid": geoid,
                "query": payload,
                "features": features,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return geoid, features, False


def item_year(item: Dict) -> int:
    value = item.get("properties", {}).get("datetime")
    if not value:
        raise ValueError(f"Item sin datetime: {item.get('id')}")
    return int(str(value)[:4])


def project_item(item: Dict):
    geometry = item.get("geometry")
    if geometry is None:
        geometry = mapping(box(*item["bbox"]))
    projected = shape(transform_geom("EPSG:4326", AREA_CRS, geometry, precision=3))
    if not projected.is_valid:
        projected = projected.buffer(0)
    return projected


def assign_year(rows: List[Dict], items: List[Dict], minimum_coverage: float):
    windows = [box(*row["bounds_5070"]) for row in rows]
    by_year: Dict[int, List[Tuple[Dict, object]]] = defaultdict(list)
    for item in items:
        if "image" not in item.get("assets", {}):
            continue
        by_year[item_year(item)].append((item, project_item(item)))
    year_results = {}
    for year, values in sorted(by_year.items()):
        geometries = [value[1] for value in values]
        tree = STRtree(geometries)
        assignments = []
        for window in windows:
            choices = []
            for raw_index in tree.query(window, predicate="intersects"):
                index = int(raw_index)
                fraction = float(window.intersection(geometries[index]).area / window.area)
                if fraction >= minimum_coverage:
                    choices.append((fraction, values[index][0]["id"], index))
            if not choices:
                assignments.append(None)
            else:
                choices.sort(key=lambda value: (-value[0], value[1]))
                assignments.append(choices[0])
        year_results[year] = (sum(value is not None for value in assignments), assignments, values)
    if not year_results:
        return None, [], {}
    selected_year = max(year_results, key=lambda year: (year_results[year][0], year))
    covered, assignments, values = year_results[selected_year]
    return selected_year, assignments, {
        "covered": covered,
        "available_years": {
            str(year): int(result[0]) for year, result in sorted(year_results.items())
        },
        "items": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Asigna el plan E4 a COGs NAIP de un solo año por tracto."
    )
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--start-year", type=int, default=2017)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument("--minimum-item-coverage", type=float, default=0.999)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-tracts", type=int)
    parser.add_argument("--tract-geoid", action="append", default=[])
    parser.add_argument("--force-query", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.start_year > args.end_year:
        raise ValueError("start-year debe ser <= end-year")
    if not 0 < args.minimum_item_coverage <= 1:
        raise ValueError("minimum-item-coverage debe estar en (0,1]")
    if args.workers < 1:
        raise ValueError("workers debe ser >= 1")
    plan_path = resolve(args.plan)
    cache_dir = resolve(args.cache_dir)
    output_manifest = resolve(args.output_manifest)
    output_summary = resolve(args.output_summary)
    output_audit = resolve(args.output_audit)
    for path in (output_manifest, output_summary, output_audit):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Ya existe {path}; usa --overwrite")

    rows = read_jsonl(plan_path)
    by_tract: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        by_tract[str(row["tract_geoid"])].append(row)
    if args.tract_geoid:
        requested = set(map(str, args.tract_geoid))
        unknown = requested.difference(by_tract)
        if unknown:
            raise ValueError(f"Tractos desconocidos: {sorted(unknown)}")
        geoids = sorted(requested)
    else:
        geoids = sorted(by_tract)
    if args.max_tracts is not None:
        if args.max_tracts < 1:
            raise ValueError("max-tracts debe ser >= 1")
        geoids = geoids[: args.max_tracts]

    started = time.perf_counter()
    query_results = {}
    cached_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                query_tract,
                geoid,
                by_tract[geoid],
                cache_dir,
                args.start_year,
                args.end_year,
                args.force_query,
            ): geoid
            for geoid in geoids
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            geoid, features, cached = future.result()
            query_results[geoid] = features
            cached_count += int(cached)
            if completed % 25 == 0 or completed == len(futures):
                print(
                    f"[stac] {completed}/{len(futures)} cached={cached_count}",
                    flush=True,
                )

    output_rows = []
    summary_rows = []
    for number, geoid in enumerate(geoids, start=1):
        tract_rows = sorted(by_tract[geoid], key=lambda row: int(row["grid_rank"]))
        selected_year, assignments, details = assign_year(
            tract_rows,
            query_results[geoid],
            args.minimum_item_coverage,
        )
        item_values = details.get("items", [])
        indexed = 0
        for row, assignment in zip(tract_rows, assignments or [None] * len(tract_rows)):
            result = dict(row)
            if assignment is None:
                result.update(
                    {
                        "imagery_status": "missing_naip",
                        "naip_year": selected_year,
                        "naip_item_id": None,
                        "naip_datetime": None,
                        "naip_gsd": None,
                        "naip_asset_href": None,
                        "naip_window_coverage": 0.0,
                    }
                )
            else:
                fraction, _, item_index = assignment
                item = item_values[item_index][0]
                result.update(
                    {
                        "imagery_status": "indexed",
                        "naip_year": selected_year,
                        "naip_item_id": item["id"],
                        "naip_datetime": item["properties"]["datetime"],
                        "naip_gsd": item["properties"].get("gsd"),
                        "naip_asset_href": item["assets"]["image"]["href"],
                        "naip_window_coverage": fraction,
                    }
                )
                indexed += 1
            output_rows.append(result)
        planned = len(tract_rows)
        summary_rows.append(
            {
                "tract_geoid": geoid,
                "legacy_split": tract_rows[0]["legacy_split"],
                "state_fips": tract_rows[0]["state_fips"],
                "planned_chips": planned,
                "indexed_chips": indexed,
                "indexed_fraction": indexed / planned,
                "selected_naip_year": selected_year,
                "available_year_coverage": json.dumps(
                    details.get("available_years", {}), sort_keys=True
                ),
                "stac_items_returned": len(query_results[geoid]),
                "inventory_status": "complete" if indexed == planned else (
                    "partial" if indexed else "missing"
                ),
            }
        )
        if number % 50 == 0 or number == len(geoids):
            print(f"[assign] {number}/{len(geoids)}", flush=True)

    output_rows.sort(key=lambda row: (row["tract_geoid"], int(row["grid_rank"])))
    write_jsonl(output_manifest, output_rows)
    summary = pd.DataFrame(summary_rows).sort_values("tract_geoid")
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_summary, index=False)
    elapsed = time.perf_counter() - started
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_plan": str(plan_path.relative_to(PROJECT_ROOT)),
        "catalog": STAC_SEARCH,
        "collection": "naip",
        "date_range": [args.start_year, args.end_year],
        "year_selection": "maximize fully covered planned windows; ties prefer latest",
        "minimum_item_coverage": args.minimum_item_coverage,
        "tracts": int(len(summary)),
        "planned_chips": int(summary["planned_chips"].sum()),
        "indexed_chips": int(summary["indexed_chips"].sum()),
        "indexed_fraction": float(
            summary["indexed_chips"].sum() / summary["planned_chips"].sum()
        ),
        "inventory_status_counts": {
            key: int(value)
            for key, value in summary["inventory_status"].value_counts().sort_index().to_dict().items()
        },
        "selected_year_counts": {
            str(int(key)): int(value)
            for key, value in summary["selected_naip_year"].dropna().value_counts().sort_index().to_dict().items()
        },
        "cached_queries": cached_count,
        "elapsed_seconds": elapsed,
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
