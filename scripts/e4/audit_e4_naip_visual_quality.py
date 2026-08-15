"""Audit every downloaded E4 NAIP JPEG and create deterministic contact sheets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import statistics
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "data/processed/e4/tract_chip_naip_download_status_2017_2022.jsonl"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/processed/e4/visual_qc"
EXPECTED_SIZE = 224


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"JSONL vacio: {path}")
    return rows


def relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def inspect_image(row: Dict, thumbnail_size: int) -> Dict:
    result = {
        "sample_id": str(row["sample_id"]),
        "tract_geoid": str(row["tract_geoid"]),
        "legacy_split": str(row["legacy_split"]),
        "state_fips": str(row["state_fips"]),
        "poverty_rate": float(row["poverty_rate"]),
        "naip_year": int(row["naip_year"]),
        "grid_rank": int(row["grid_rank"]),
        "image_path": str(row["local_image_path"]),
        "status": "ok",
        "error": "",
    }
    path = resolve(Path(result["image_path"]))
    try:
        payload = path.read_bytes()
        result["file_bytes"] = len(payload)
        result["file_sha256"] = hashlib.sha256(payload).hexdigest()
        with Image.open(BytesIO(payload)) as source:
            source.load()
            result["width"], result["height"] = source.size
            result["mode"] = source.mode
            if source.size != (EXPECTED_SIZE, EXPECTED_SIZE):
                result["status"] = "invalid_dimensions"
            rgb = source.convert("RGB")
            small = rgb.resize((thumbnail_size, thumbnail_size), Image.Resampling.BOX)
        array = np.asarray(small, dtype=np.float32)
        luminance = (
            0.2126 * array[:, :, 0]
            + 0.7152 * array[:, :, 1]
            + 0.0722 * array[:, :, 2]
        )
        result.update(
            {
                "mean_r": float(array[:, :, 0].mean()),
                "mean_g": float(array[:, :, 1].mean()),
                "mean_b": float(array[:, :, 2].mean()),
                "mean_luminance": float(luminance.mean()),
                "std_luminance": float(luminance.std()),
                "dark_fraction": float(np.mean(luminance <= 5.0)),
                "bright_fraction": float(np.mean(luminance >= 250.0)),
            }
        )
        flags = []
        if result["mean_luminance"] < 15:
            flags.append("very_dark")
        if result["mean_luminance"] > 240:
            flags.append("very_bright")
        if result["std_luminance"] < 8:
            flags.append("low_contrast")
        if result["dark_fraction"] > 0.5:
            flags.append("mostly_black")
        if result["bright_fraction"] > 0.5:
            flags.append("mostly_white")
        result["quality_flags"] = "|".join(flags)
    except Exception as error:
        result["status"] = "corrupt"
        result["error"] = f"{type(error).__name__}: {error}"
        for field in (
            "file_bytes",
            "file_sha256",
            "width",
            "height",
            "mode",
            "mean_r",
            "mean_g",
            "mean_b",
            "mean_luminance",
            "std_luminance",
            "dark_fraction",
            "bright_fraction",
        ):
            result.setdefault(field, None)
        result["quality_flags"] = "corrupt"
    return result


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evenly_spaced(rows: List[Dict], count: int, key) -> List[Dict]:
    if not rows:
        return []
    ordered = sorted(rows, key=key)
    indices = np.linspace(0, len(ordered) - 1, min(count, len(ordered)), dtype=int)
    return [ordered[int(index)] for index in indices]


def contact_sheet(
    selections: List[Tuple[Dict, str]],
    output_path: Path,
    columns: int = 6,
    thumb_size: int = 192,
) -> None:
    if not selections:
        return
    caption_height = 54
    cell_width = thumb_size
    cell_height = thumb_size + caption_height
    rows = (len(selections) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (record, group) in enumerate(selections):
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        path = resolve(Path(record["image_path"]))
        with Image.open(path) as source:
            image = ImageOps.fit(source.convert("RGB"), (thumb_size, thumb_size))
        canvas.paste(image, (x, y))
        caption = (
            f"{group} | {record['tract_geoid']} #{record['grid_rank']}\n"
            f"y={record['naip_year']} p={record['poverty_rate']:.3f} "
            f"mu={record['mean_luminance']:.1f} sd={record['std_luminance']:.1f}"
        )
        draw.multiline_text((x + 3, y + thumb_size + 3), caption, fill="black", spacing=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=92, subsampling=0)


def summary(values: Iterable[float]) -> Dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    return {
        "min": float(array.min()),
        "q01": float(np.quantile(array, 0.01)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "q99": float(np.quantile(array, 0.99)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audita JPEG NAIP E4 y genera mosaicos de inspeccion visual."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--thumbnail-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.thumbnail_size < 8:
        raise ValueError("workers debe ser >=1 y thumbnail-size >=8")

    manifest_path = resolve(args.manifest)
    output_dir = resolve(args.output_dir)
    csv_path = output_dir / "image_quality.csv"
    audit_path = output_dir / "visual_quality_audit.json"
    sheet_paths = {
        "year": output_dir / "contact_year_stratified.jpg",
        "extremes": output_dir / "contact_quality_extremes.jpg",
        "tracts": output_dir / "contact_tract_poverty_examples.jpg",
    }
    outputs = [csv_path, audit_path, *sheet_paths.values()]
    if any(path.exists() for path in outputs) and not args.overwrite:
        raise FileExistsError(f"Ya existen salidas en {output_dir}; usa --overwrite")

    source_rows = load_jsonl(manifest_path)
    downloaded = [row for row in source_rows if row.get("download_status") == "downloaded"]
    if not downloaded:
        raise ValueError("El manifiesto no contiene imagenes descargadas")
    print(f"Inspeccionando {len(downloaded)} JPEG...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(
            executor.map(
                lambda row: inspect_image(row, args.thumbnail_size),
                downloaded,
                chunksize=32,
            )
        )
    results.sort(key=lambda row: row["sample_id"])
    write_csv(csv_path, results)

    valid = [row for row in results if row["status"] == "ok"]
    flag_counts = Counter()
    for row in valid:
        flag_counts.update(flag for flag in row["quality_flags"].split("|") if flag)
    hashes: Dict[str, List[str]] = defaultdict(list)
    for row in valid:
        hashes[row["file_sha256"]].append(row["sample_id"])
    duplicate_groups = [values for values in hashes.values() if len(values) > 1]

    rng = random.Random(args.seed)
    by_year: Dict[int, List[Dict]] = defaultdict(list)
    for row in valid:
        by_year[int(row["naip_year"])].append(row)
    year_selection: List[Tuple[Dict, str]] = []
    for year, rows in sorted(by_year.items()):
        chosen = rng.sample(rows, min(12, len(rows)))
        year_selection.extend((row, str(year)) for row in chosen)
    contact_sheet(year_selection, sheet_paths["year"])

    extreme_selection: List[Tuple[Dict, str]] = []
    extreme_selection.extend(
        (row, "dark") for row in sorted(valid, key=lambda r: r["mean_luminance"])[:12]
    )
    extreme_selection.extend(
        (row, "bright")
        for row in sorted(valid, key=lambda r: r["mean_luminance"], reverse=True)[:12]
    )
    extreme_selection.extend(
        (row, "low-sd") for row in sorted(valid, key=lambda r: r["std_luminance"])[:12]
    )
    extreme_selection.extend(
        (row, "dark-frac")
        for row in sorted(valid, key=lambda r: r["dark_fraction"], reverse=True)[:12]
    )
    contact_sheet(extreme_selection, sheet_paths["extremes"])

    by_tract: Dict[str, List[Dict]] = defaultdict(list)
    for row in valid:
        by_tract[row["tract_geoid"]].append(row)
    tract_representatives = [
        min(rows, key=lambda row: row["grid_rank"]) for rows in by_tract.values()
    ]
    chosen_tracts = evenly_spaced(
        tract_representatives, 6, key=lambda row: (row["poverty_rate"], row["tract_geoid"])
    )
    tract_selection: List[Tuple[Dict, str]] = []
    for representative in chosen_tracts:
        geoid = representative["tract_geoid"]
        chosen = evenly_spaced(by_tract[geoid], 8, key=lambda row: row["grid_rank"])
        tract_selection.extend((row, f"p{representative['poverty_rate']:.2f}") for row in chosen)
    contact_sheet(tract_selection, sheet_paths["tracts"])

    years = {
        str(year): {
            "images": len(rows),
            "tracts": len({row["tract_geoid"] for row in rows}),
            "mean_luminance": statistics.fmean(row["mean_luminance"] for row in rows),
            "mean_contrast": statistics.fmean(row["std_luminance"] for row in rows),
        }
        for year, rows in sorted(by_year.items())
    }
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": relative(manifest_path),
        "thresholds": {
            "very_dark_mean_below": 15,
            "very_bright_mean_above": 240,
            "low_contrast_std_below": 8,
            "mostly_black_fraction_above": 0.5,
            "mostly_white_fraction_above": 0.5,
        },
        "manifest_rows": len(source_rows),
        "downloaded_rows": len(downloaded),
        "valid_images": len(valid),
        "status_counts": dict(sorted(Counter(row["status"] for row in results).items())),
        "quality_flag_counts": dict(sorted(flag_counts.items())),
        "exact_duplicate_groups": len(duplicate_groups),
        "images_in_exact_duplicate_groups": sum(len(group) for group in duplicate_groups),
        "duplicate_examples": duplicate_groups[:20],
        "tracts_with_valid_images": len(by_tract),
        "years": years,
        "luminance": summary(row["mean_luminance"] for row in valid),
        "contrast": summary(row["std_luminance"] for row in valid),
        "file_bytes": summary(row["file_bytes"] for row in valid),
        "outputs": {
            "image_quality_csv": relative(csv_path),
            **{name: relative(path) for name, path in sheet_paths.items()},
        },
    }
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
