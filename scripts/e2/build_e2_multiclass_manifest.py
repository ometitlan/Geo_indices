"""Build chip manifests from NAIP and raw NLCD codes.

E2 keeps NLCD class mapping local so we can test richer taxonomies without
exporting new labels from Earth Engine every time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.raster_geometry import bounds_area, bounds_intersection_area, chip_bounds


TAXONOMIES = {
    "e2_4class": {
        "class_names": ["vegetation", "barren", "water", "urban"],
        "codes": {
            "water": [11, 12],
            "urban": [21, 22, 23, 24],
            "barren": [31],
            "vegetation": [41, 42, 43, 51, 52, 71, 72, 73, 74, 81, 82, 90, 95],
        },
    },
    "e2_6class": {
        "class_names": ["tree", "low_vegetation", "crop", "barren", "water", "urban"],
        "codes": {
            "water": [11, 12],
            "urban": [21, 22, 23, 24],
            "barren": [31],
            "tree": [41, 42, 43],
            "low_vegetation": [51, 52, 71, 72, 73, 74, 90, 95],
            "crop": [81, 82],
        },
    },
    "e2_8class": {
        "class_names": ["water", "urban", "barren", "forest", "shrub_scrub", "herbaceous", "crop", "wetland"],
        "codes": {
            "water": [11, 12],
            "urban": [21, 22, 23, 24],
            "barren": [31],
            "forest": [41, 42, 43],
            "shrub_scrub": [51, 52],
            "herbaceous": [71, 72, 73, 74],
            "crop": [81, 82],
            "wetland": [90, 95],
        },
    },
    "e2_8class_barren3": {
        "class_names": [
            "tree",
            "low_vegetation",
            "crop",
            "barren_natural",
            "barren_saline",
            "barren_mining",
            "water",
            "urban",
        ],
        "codes": {
            "water": [11, 12],
            "urban": [21, 22, 23, 24],
            "barren_natural": [31],
            "tree": [41, 42, 43],
            "low_vegetation": [51, 52, 71, 72, 73, 74, 90, 95],
            "crop": [81, 82],
        },
        # NLCD has only one Barren Land code (31). These overrides are weak
        # regional annotations for small AOIs selected around known landforms.
        "region_code_overrides": {
            "barren_saline": {
                "codes": [31],
                "regions": [
                    "soil_alvord_desert_or",
                    "soil_black_rock_nv",
                    "soil_bonneville_ut",
                    "soil_soda_lake_ca",
                    "soil_trona_pinnacles_ca",
                    "soil_white_sands_nm",
                    "water_great_salt_lake_ut",
                    "water_salton_sea_ca",
                ],
            },
            "barren_mining": {
                "codes": [31],
                "regions": [
                    "soil_bingham_mine_ut",
                    "soil_grants_mine_nm",
                    "soil_hibbing_mine_mn",
                    "soil_kennecott_tailings_ut",
                    "soil_morenci_mine_az",
                    "soil_powder_river_mine_wy",
                    "soil_sierrita_mine_az",
                ],
            },
        },
        "label_quality": "weak_region_annotation_over_nlcd_31",
    },
}


def build_code_to_class(taxonomy: dict, region: Optional[str] = None) -> Dict[int, int]:
    class_names = taxonomy["class_names"]
    name_to_idx = {name: idx for idx, name in enumerate(class_names)}
    code_to_class: Dict[int, int] = {}
    for class_name, codes in taxonomy["codes"].items():
        if class_name not in name_to_idx:
            raise ValueError(f"Clase {class_name} no existe en class_names")
        for code in codes:
            code_to_class[int(code)] = name_to_idx[class_name]

    matching_overrides = []
    for class_name, override in taxonomy.get("region_code_overrides", {}).items():
        if class_name not in name_to_idx:
            raise ValueError(f"Clase regional {class_name} no existe en class_names")
        if region in override["regions"]:
            matching_overrides.append(class_name)
            for code in override["codes"]:
                code_to_class[int(code)] = name_to_idx[class_name]
    if len(matching_overrides) > 1:
        raise ValueError(
            f"La region {region} aparece en overrides incompatibles: "
            f"{matching_overrides}"
        )
    return code_to_class


def verify_e2_raster_pair(
    naip_path: Path,
    nlcd_raw_path: Path,
    min_naip_overlap: float = 0.95,
) -> Dict[str, float]:
    """Check CRS and that NLCD raw covers the NAIP footprint.

    GEE exports snap NAIP and NLCD to different native grids. For E2 chip labels
    the critical condition is NAIP coverage by NLCD; the NLCD export may be
    slightly larger than the NAIP footprint without invalidating chips.
    """
    with rasterio.open(naip_path) as naip_src, rasterio.open(nlcd_raw_path) as nlcd_src:
        if naip_src.crs != nlcd_src.crs:
            raise ValueError(
                f"CRS distinto para {naip_path} y {nlcd_raw_path}: "
                f"{naip_src.crs} vs {nlcd_src.crs}"
            )

        intersection = bounds_intersection_area(naip_src.bounds, nlcd_src.bounds)
        naip_area = bounds_area(naip_src.bounds)
        nlcd_area = bounds_area(nlcd_src.bounds)
        naip_overlap = intersection / naip_area if naip_area > 0 else 0.0
        nlcd_overlap = intersection / nlcd_area if nlcd_area > 0 else 0.0

    if naip_overlap < min_naip_overlap:
        raise ValueError(
            "NLCD raw no cubre suficiente el NAIP: "
            f"naip_overlap={naip_overlap:.3f}, nlcd_overlap={nlcd_overlap:.3f}"
        )

    return {
        "intersection_area": float(intersection),
        "naip_overlap": float(naip_overlap),
        "nlcd_overlap": float(nlcd_overlap),
    }


def find_regions(input_root: Path) -> List[Tuple[str, Path, Path]]:
    regions: List[Tuple[str, Path, Path]] = []
    if not input_root.exists():
        return regions
    for region_dir in sorted(input_root.iterdir()):
        if not region_dir.is_dir():
            continue
        naip_path = region_dir / "naip.tif"
        nlcd_raw_path = region_dir / "nlcd_raw.tif"
        if naip_path.exists() and nlcd_raw_path.exists():
            regions.append((region_dir.name, naip_path, nlcd_raw_path))
    return regions


def weighted_raw_nlcd_proportions(
    nlcd_src,
    chip_bounds_xy: Tuple[float, float, float, float],
    code_to_class: Dict[int, int],
    num_classes: int,
) -> Tuple[np.ndarray, float, Tuple[int, int, int, int]]:
    xmin, ymin, xmax, ymax = chip_bounds_xy
    tf = nlcd_src.transform
    res_x = abs(tf.a)
    res_y = abs(tf.e)
    chip_area = max(0.0, xmax - xmin) * max(0.0, ymax - ymin)

    row_top, col_left = nlcd_src.index(xmin, ymax)
    row_bot, col_right = nlcd_src.index(xmax, ymin)
    r0 = max(0, min(row_top, row_bot))
    r1 = min(nlcd_src.height, max(row_top, row_bot) + 1)
    c0 = max(0, min(col_left, col_right))
    c1 = min(nlcd_src.width, max(col_left, col_right) + 1)

    if r0 >= r1 or c0 >= c1:
        return np.zeros(num_classes, dtype=np.float32), 0.0, (r0, r1, c0, c1)

    nlcd = nlcd_src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    area_by_class = np.zeros(num_classes, dtype=np.float64)
    valid_area = 0.0

    for rr in range(r0, r1):
        for cc in range(c0, c1):
            raw_code = int(nlcd[rr - r0, cc - c0])
            cls = code_to_class.get(raw_code)
            if cls is None:
                continue

            px_xmin = tf.c + cc * tf.a
            px_xmax = px_xmin + res_x
            px_ymax = tf.f + rr * tf.e
            px_ymin = px_ymax - res_y

            ix_min = max(xmin, min(px_xmin, px_xmax))
            ix_max = min(xmax, max(px_xmin, px_xmax))
            iy_min = max(ymin, min(px_ymin, px_ymax))
            iy_max = min(ymax, max(px_ymin, px_ymax))
            if ix_max <= ix_min or iy_max <= iy_min:
                continue

            area = (ix_max - ix_min) * (iy_max - iy_min)
            area_by_class[cls] += area
            valid_area += area

    if valid_area <= 0 or chip_area <= 0:
        return np.zeros(num_classes, dtype=np.float32), 0.0, (r0, r1, c0, c1)

    return (area_by_class / valid_area).astype(np.float32), float(valid_area / chip_area), (r0, r1, c0, c1)


def iter_region_chip_records(
    region: str,
    naip_path: Path,
    nlcd_raw_path: Path,
    root: Path,
    taxonomy_name: str,
    class_names: List[str],
    code_to_class: Dict[int, int],
    chip_size: int,
    stride: int,
    min_valid_ratio: float,
    max_chips: Optional[int],
) -> Iterable[Dict]:
    pair_check = verify_e2_raster_pair(naip_path, nlcd_raw_path)
    emitted = 0

    with rasterio.open(naip_path) as naip_src, rasterio.open(nlcd_raw_path) as nlcd_src:
        if naip_src.count < 3:
            raise ValueError(f"NAIP necesita al menos 3 bandas RGB: {naip_path}")

        for row in range(0, naip_src.height - chip_size + 1, stride):
            for col in range(0, naip_src.width - chip_size + 1, stride):
                bounds = chip_bounds(naip_src, row, col, chip_size)
                target, valid_ratio, nlcd_window = weighted_raw_nlcd_proportions(
                    nlcd_src=nlcd_src,
                    chip_bounds_xy=bounds,
                    code_to_class=code_to_class,
                    num_classes=len(class_names),
                )
                if valid_ratio < min_valid_ratio:
                    continue

                yield {
                    "sample_id": f"{region}_r{row}_c{col}",
                    "region": region,
                    "naip_path": str(naip_path.resolve().relative_to(root.resolve())),
                    "nlcd_raw_path": str(nlcd_raw_path.resolve().relative_to(root.resolve())),
                    "row": int(row),
                    "col": int(col),
                    "chip_size": int(chip_size),
                    "stride": int(stride),
                    "bounds": [float(v) for v in bounds],
                    "target": [float(v) for v in target],
                    "target_names": class_names,
                    "taxonomy": taxonomy_name,
                    "taxonomy_label_quality": TAXONOMIES[taxonomy_name].get(
                        "label_quality",
                        "nlcd_code_mapping",
                    ),
                    "valid_ratio": float(valid_ratio),
                    "nlcd_window_rc": [int(v) for v in nlcd_window],
                    "pair_overlap": pair_check,
                }
                emitted += 1
                if max_chips is not None and emitted >= max_chips:
                    return


def write_manifest(
    input_root: Path,
    output_path: Path,
    taxonomy_name: str,
    chip_size: int,
    stride: int,
    min_valid_ratio: float,
    max_chips_per_region: Optional[int],
) -> Dict[str, int]:
    taxonomy = TAXONOMIES[taxonomy_name]
    class_names = list(taxonomy["class_names"])

    regions = find_regions(input_root)
    if not regions:
        raise FileNotFoundError(
            f"No encontre pares <region>/naip.tif y <region>/nlcd_raw.tif en {input_root}. "
            "Reexporta con EXPORT_NLCD_RAW=true y organiza con scripts/e0/organize_gee_e0_exports.py."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    per_region: Dict[str, int] = {}
    with output_path.open("w", encoding="utf-8") as f:
        for region, naip_path, nlcd_raw_path in regions:
            count = 0
            code_to_class = build_code_to_class(taxonomy, region=region)
            for record in iter_region_chip_records(
                region=region,
                naip_path=naip_path,
                nlcd_raw_path=nlcd_raw_path,
                root=PROJECT_ROOT,
                taxonomy_name=taxonomy_name,
                class_names=class_names,
                code_to_class=code_to_class,
                chip_size=chip_size,
                stride=stride,
                min_valid_ratio=min_valid_ratio,
                max_chips=max_chips_per_region,
            ):
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                total += 1
            per_region[region] = count

    return {"total": total, **{f"region_{name}": count for name, count in sorted(per_region.items())}}


def parse_args():
    parser = argparse.ArgumentParser(description="Build E2 multiclass chip manifest from raw NLCD.")
    parser.add_argument("--input-root", type=Path, default=PROJECT_ROOT / "data" / "raw" / "e0")
    parser.add_argument("--taxonomy", choices=sorted(TAXONOMIES), default="e2_6class")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chip-size", type=int, default=224)
    parser.add_argument("--stride", type=int, default=224)
    parser.add_argument("--min-valid-ratio", type=float, default=0.8)
    parser.add_argument("--max-chips-per-region", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    output = args.output or PROJECT_ROOT / "data" / "processed" / "e2" / f"chips_{args.taxonomy}.jsonl"
    summary = write_manifest(
        input_root=args.input_root,
        output_path=output,
        taxonomy_name=args.taxonomy,
        chip_size=args.chip_size,
        stride=args.stride,
        min_valid_ratio=args.min_valid_ratio,
        max_chips_per_region=args.max_chips_per_region,
    )
    print(f"manifest: {output}")
    print(f"taxonomy: {args.taxonomy}")
    print("classes:", ", ".join(TAXONOMIES[args.taxonomy]["class_names"]))
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
