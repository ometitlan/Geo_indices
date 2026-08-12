"""Select screened E2 expansion candidates and build an export catalog."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "e2" / "e2_expansion_v3_screening.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "configs" / "e2" / "e2_expansion_regions_v3_selected.json"
DEFAULT_SUMMARY = (
    PROJECT_ROOT
    / "outputs"
    / "e2"
    / "dataset_expansion"
    / "e2_expansion_v3_selected_summary.csv"
)
CLASS_ORDER = ["tree", "low_vegetation", "crop", "barren", "water", "urban"]


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_float(row: Dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value in ("", None):
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


def parse_int(row: Dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key, "")
    if value in ("", None):
        return default
    try:
        return int(float(value))
    except ValueError:
        return default


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def class_config(payload: Dict) -> Dict[str, Dict]:
    out = {}
    for item in payload["classes"]:
        out[item["name"]] = item
    return out


def row_is_valid(row: Dict[str, str], target_class: str, cfg: Dict) -> bool:
    if row.get("target_class") != target_class:
        return False
    target_prop = parse_float(row, "target_prop")
    if math.isnan(target_prop) or target_prop < float(cfg.get("min_target_prop", 0.0)):
        return False
    if parse_int(row, "naip_count") < int(cfg.get("min_naip_count", 1)):
        return False
    for key in ("xmin", "ymin", "xmax", "ymax", "lon", "lat"):
        if math.isnan(parse_float(row, key)):
            return False
    return True


def candidate_sort_key(row: Dict[str, str]) -> tuple:
    target_class = row.get("target_class", "")
    dominant_class = row.get("dominant_class", "")
    target_prop = parse_float(row, "target_prop")
    dominant_prop = parse_float(row, "dominant_prop")
    naip_count = parse_int(row, "naip_count")
    # Prefer candidates where NLCD agrees that the target class is dominant,
    # then purer candidates, then more NAIP coverage.
    return (
        dominant_class == target_class,
        target_prop if not math.isnan(target_prop) else -1.0,
        dominant_prop if not math.isnan(dominant_prop) else -1.0,
        naip_count,
    )


def key_prefix(class_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", class_name.lower()).strip("_")


def build_region(row: Dict[str, str], index: int) -> Dict:
    target_class = row["target_class"]
    key = f"v3_{key_prefix(target_class)}_{index:03d}"
    bbox = [
        round(parse_float(row, "xmin"), 6),
        round(parse_float(row, "ymin"), 6),
        round(parse_float(row, "xmax"), 6),
        round(parse_float(row, "ymax"), 6),
    ]
    target_prop = parse_float(row, "target_prop")
    dominant_prop = parse_float(row, "dominant_prop")
    dominant_class = row.get("dominant_class", "")
    naip_count = parse_int(row, "naip_count")
    lon = parse_float(row, "lon")
    lat = parse_float(row, "lat")
    return {
        "key": key,
        "target_class": target_class,
        "visual_subtype": "nlcd_screened",
        "bbox": bbox,
        "priority": 1,
        "notes": (
            "V3 screened candidate; "
            f"target_prop={target_prop:.3f}; "
            f"dominant={dominant_class}:{dominant_prop:.3f}; "
            f"naip_count={naip_count}; "
            f"center=({lon:.5f},{lat:.5f})."
        ),
        "screening": {
            "target_prop": round(target_prop, 6),
            "dominant_class": dominant_class,
            "dominant_prop": round(dominant_prop, 6),
            "naip_count": naip_count,
            "lon": round(lon, 6),
            "lat": round(lat, 6),
            "tree": round(parse_float(row, "tree"), 6),
            "low_vegetation": round(parse_float(row, "low_vegetation"), 6),
            "crop": round(parse_float(row, "crop"), 6),
            "barren": round(parse_float(row, "barren"), 6),
            "water": round(parse_float(row, "water"), 6),
            "urban": round(parse_float(row, "urban"), 6),
        },
    }


def write_summary(path: Path, regions: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "key",
        "target_class",
        "target_prop",
        "dominant_class",
        "dominant_prop",
        "naip_count",
        "lon",
        "lat",
        "tree",
        "low_vegetation",
        "crop",
        "barren",
        "water",
        "urban",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for region in regions:
            screening = region["screening"]
            writer.writerow(
                {
                    "key": region["key"],
                    "target_class": region["target_class"],
                    **screening,
                }
            )


def select_regions(
    rows: Iterable[Dict[str, str]],
    payload: Dict,
    target_per_class: int | None = None,
) -> List[Dict]:
    rows_by_class = defaultdict(list)
    cfg_by_class = class_config(payload)
    for row in rows:
        target_class = row.get("target_class", "")
        if target_class not in cfg_by_class:
            continue
        if row_is_valid(row, target_class, cfg_by_class[target_class]):
            rows_by_class[target_class].append(row)

    selected: List[Dict] = []
    for class_name in CLASS_ORDER:
        candidates = sorted(
            rows_by_class[class_name],
            key=candidate_sort_key,
            reverse=True,
        )
        limit = int(target_per_class or payload.get("target_selected_per_class", 60))
        for rank, row in enumerate(candidates[:limit], start=1):
            selected.append(build_region(row, rank))
    return selected


def build_catalog(payload: Dict, regions: Sequence[Dict]) -> Dict:
    return {
        "version": "e2_expansion_regions_v3_selected",
        "description": (
            "Selected V3 E2 expansion AOIs from NLCD-screened candidates. "
            "Export NAIP plus NLCD raw and derive taxonomies locally."
        ),
        "drive_folder": payload.get("raw_drive_folder", "HACK_E2_EXPANSION_V3_RAW"),
        "batch_prefix": payload.get("batch_prefix", "expansion_v3"),
        "batch_size": int(payload.get("batch_size", 12)),
        "regions": list(regions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select E2 V3 candidates from a GEE screening CSV"
    )
    parser.add_argument("--csv", type=Path, required=True, help="Downloaded GEE CSV")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=None,
        help="Override selected candidates per class",
    )
    args = parser.parse_args()

    csv_path = args.csv.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    summary_path = args.summary_csv.expanduser().resolve()

    payload = load_json(config_path)
    rows = read_csv(csv_path)
    selected = select_regions(rows, payload, args.target_per_class)
    catalog = build_catalog(payload, selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary(summary_path, selected)

    by_class = Counter(region["target_class"] for region in selected)
    print(f"Input candidates: {len(rows)}")
    print(f"Selected regions: {len(selected)}")
    print(f"Selected by class: {dict(by_class)}")
    print(f"Catalog: {output_path}")
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
