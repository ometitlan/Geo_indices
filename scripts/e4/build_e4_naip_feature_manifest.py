"""Freeze the canonical manifest used for full E4 NAIP feature extraction."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOWNLOAD_MANIFEST = (
    PROJECT_ROOT
    / "data/processed/e4/tract_chip_naip_download_status_2017_2022.jsonl"
)
DEFAULT_QUALITY_AUDIT = PROJECT_ROOT / "data/processed/e4/visual_qc/visual_quality_audit.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/processed/e4/naip_feature_dataset_2017_2022"


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"JSONL vacio: {path}")
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-manifest", type=Path, default=DEFAULT_DOWNLOAD_MANIFEST)
    parser.add_argument("--quality-audit", type=Path, default=DEFAULT_QUALITY_AUDIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    download_manifest = resolve(args.download_manifest)
    quality_audit_path = resolve(args.quality_audit)
    output_dir = resolve(args.output_dir)
    chip_manifest = output_dir / "chips.jsonl"
    tract_table = output_dir / "tracts.csv"
    audit_path = output_dir / "audit.json"
    outputs = (chip_manifest, tract_table, audit_path)
    if any(path.exists() for path in outputs) and not args.overwrite:
        raise FileExistsError(f"Ya existen salidas en {output_dir}; usa --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_rows = read_jsonl(download_manifest)
    valid = [row for row in source_rows if row.get("download_status") == "downloaded"]
    if not valid:
        raise ValueError("No hay imagenes con download_status=downloaded")
    valid.sort(key=lambda row: (str(row["tract_geoid"]), int(row["grid_rank"])))
    quality_audit = json.loads(quality_audit_path.read_text(encoding="utf-8"))
    if len(valid) != int(quality_audit["valid_images"]):
        raise ValueError(
            f"Manifest y QC discrepan: {len(valid)} != {quality_audit['valid_images']}"
        )
    if int(quality_audit["exact_duplicate_groups"]) != 0:
        raise ValueError("El control visual reporta duplicados exactos")

    sample_ids = [str(row["sample_id"]) for row in valid]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Hay sample_id duplicados")

    feature_rows: List[Dict] = []
    by_tract: Dict[str, List[Dict]] = defaultdict(list)
    for row in valid:
        image_path = row.get("local_image_path")
        if not image_path:
            raise ValueError(f"Imagen sin ruta local: {row['sample_id']}")
        absolute_image = resolve(Path(image_path))
        if not absolute_image.is_file() or absolute_image.stat().st_size == 0:
            raise FileNotFoundError(absolute_image)
        feature = {
            "sample_id": str(row["sample_id"]),
            "tract_geoid": str(row["tract_geoid"]),
            "state_fips": str(row["state_fips"]).zfill(2),
            "county_fips": str(row["county_fips"]).zfill(3),
            "poverty_rate": float(row["poverty_rate"]),
            "universe_population": float(row["universe_population"]),
            "legacy_split": str(row["legacy_split"]),
            "grid_rank": int(row["grid_rank"]),
            "center_longitude": float(row["center_longitude"]),
            "center_latitude": float(row["center_latitude"]),
            "bounds_5070": list(map(float, row["bounds_5070"])),
            "chip_size_m": float(row["chip_size_m"]),
            "tract_inside_ratio": float(row["tract_inside_ratio"]),
            "naip_year": int(row["naip_year"]),
            "naip_item_id": str(row["naip_item_id"]),
            "naip_datetime": str(row["naip_datetime"]),
            "naip_gsd": float(row["naip_gsd"]),
            "image_path": absolute_image.relative_to(PROJECT_ROOT).as_posix(),
        }
        feature_rows.append(feature)
        by_tract[feature["tract_geoid"]].append(feature)

    tract_rows: List[Dict] = []
    for geoid, rows in sorted(by_tract.items()):
        poverty_values = {row["poverty_rate"] for row in rows}
        universe_values = {row["universe_population"] for row in rows}
        years = {row["naip_year"] for row in rows}
        if len(poverty_values) != 1 or len(universe_values) != 1 or len(years) != 1:
            raise ValueError(f"Metadatos inconsistentes en tracto {geoid}")
        first = rows[0]
        tract_rows.append(
            {
                "tract_geoid": geoid,
                "state_fips": first["state_fips"],
                "county_fips": first["county_fips"],
                "county_geoid": first["state_fips"] + first["county_fips"],
                "poverty_rate": first["poverty_rate"],
                "universe_population": first["universe_population"],
                "naip_year": first["naip_year"],
                "chip_count": len(rows),
                "legacy_split": first["legacy_split"],
            }
        )

    write_jsonl(chip_manifest, feature_rows)
    with tract_table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tract_rows[0]))
        writer.writeheader()
        writer.writerows(tract_rows)

    counts = sorted(row["chip_count"] for row in tract_rows)
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "canonical split-independent input order for frozen DINOv3 extraction",
        "source_download_manifest": download_manifest.relative_to(PROJECT_ROOT).as_posix(),
        "source_download_manifest_sha256": sha256_file(download_manifest),
        "source_quality_audit": quality_audit_path.relative_to(PROJECT_ROOT).as_posix(),
        "chip_manifest": chip_manifest.relative_to(PROJECT_ROOT).as_posix(),
        "chip_manifest_sha256": sha256_file(chip_manifest),
        "tract_table": tract_table.relative_to(PROJECT_ROOT).as_posix(),
        "tract_table_sha256": sha256_file(tract_table),
        "chips": len(feature_rows),
        "tracts": len(tract_rows),
        "states": len({row["state_fips"] for row in tract_rows}),
        "counties": len({row["county_geoid"] for row in tract_rows}),
        "chips_per_tract": {
            "min": counts[0],
            "median": counts[len(counts) // 2],
            "max": counts[-1],
        },
        "one_naip_year_per_tract": all(
            len({row["naip_year"] for row in rows}) == 1 for rows in by_tract.values()
        ),
        "split_status": "not assigned; legacy_split retained only for traceability",
    }
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
