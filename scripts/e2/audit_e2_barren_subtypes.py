"""Create a visual and numeric audit for the three E2 barren subclasses."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import Window


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_MANIFEST = (
    PROJECT_ROOT / "data" / "processed" / "e2" / "chips_e2_8class_barren3.jsonl"
)
DEFAULT_SPLIT = PROJECT_ROOT / "configs" / "e2" / "e2_6class_reference_split.json"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "docs"
    / "experiments"
    / "figures"
    / "e2_barren_subtypes_v1"
)
BARREN_CLASSES = ["barren_natural", "barren_saline", "barren_mining"]
CLASS_TITLES = {
    "barren_natural": "Natural: arena, roca y desierto",
    "barren_saline": "Salino: salar, playa y yeso",
    "barren_mining": "Minero: mina, relave y extraccion",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audita soporte y ejemplos visuales de barren3."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--regions-per-class", type=int, default=8)
    return parser.parse_args()


def load_records(path: Path) -> List[Dict]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def summarize_support(
    records: Sequence[Dict],
    test_regions: Sequence[str],
) -> Dict:
    class_names = list(records[0]["target_names"])
    class_indices = {name: class_names.index(name) for name in BARREN_CLASSES}
    test = set(test_regions)
    result = {}
    scopes = {
        "all": lambda record: True,
        "development": lambda record: record["region"] not in test,
        "test": lambda record: record["region"] in test,
    }
    for scope_name, include in scopes.items():
        rows = {}
        for class_name, class_index in class_indices.items():
            values = np.asarray(
                [
                    record["target"][class_index]
                    for record in records
                    if include(record)
                ],
                dtype=np.float64,
            )
            rows[class_name] = {
                "equivalent_chips": float(values.sum()),
                "present_chips": int(np.sum(values > 0)),
                "dominant_or_half_chips": int(np.sum(values >= 0.5)),
                "pure_98_chips": int(np.sum(values >= 0.98)),
            }
        result[scope_name] = rows
    return result


def representative_records(
    records: Sequence[Dict],
    class_name: str,
    limit: int,
) -> List[Dict]:
    class_names = list(records[0]["target_names"])
    class_index = class_names.index(class_name)
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        value = float(record["target"][class_index])
        if value > 0:
            grouped[record["region"]].append(record)

    region_rows = []
    for region, candidates in grouped.items():
        equivalent = sum(float(row["target"][class_index]) for row in candidates)
        best = max(
            candidates,
            key=lambda row: (float(row["target"][class_index]), row["sample_id"]),
        )
        region_rows.append((equivalent, region, best))
    region_rows.sort(reverse=True)
    return [row[2] for row in region_rows[:limit]]


def read_rgb(record: Dict) -> np.ndarray:
    path = (PROJECT_ROOT / record["naip_path"]).resolve()
    with rasterio.open(path) as src:
        image = src.read(
            [1, 2, 3],
            window=Window(
                record["col"],
                record["row"],
                record["chip_size"],
                record["chip_size"],
            ),
        ).astype(np.float32)
    image = np.moveaxis(image, 0, -1)
    low, high = np.percentile(image, [2, 98], axis=(0, 1), keepdims=True)
    return np.clip((image - low) / np.maximum(high - low, 1.0), 0.0, 1.0)


def plot_montage(
    records: Sequence[Dict],
    regions_per_class: int,
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        len(BARREN_CLASSES),
        regions_per_class,
        figsize=(2.5 * regions_per_class, 7.8),
        squeeze=False,
    )
    class_names = list(records[0]["target_names"])
    for row_index, class_name in enumerate(BARREN_CLASSES):
        class_index = class_names.index(class_name)
        representatives = representative_records(
            records,
            class_name,
            regions_per_class,
        )
        for column_index, axis in enumerate(axes[row_index]):
            axis.axis("off")
            if column_index >= len(representatives):
                continue
            record = representatives[column_index]
            axis.imshow(read_rgb(record))
            fraction = float(record["target"][class_index])
            short_region = record["region"].replace("soil_", "").replace("water_", "")
            axis.set_title(
                f"{short_region}\nfraccion={fraction:.2f}",
                fontsize=8,
            )
        figure.text(
            0.012,
            0.80 - row_index * 0.29,
            CLASS_TITLES[class_name],
            rotation=90,
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
        )
    figure.suptitle(
        "Auditoria visual de subclases barren v1\n"
        "Cada imagen es el chip con mayor fraccion del subtipo en una region.",
        fontsize=14,
    )
    figure.tight_layout(rect=(0.035, 0, 1, 0.94))
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    manifest = args.manifest.expanduser().resolve()
    split_config = args.split_config.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(manifest)
    split = json.loads(split_config.read_text(encoding="utf-8"))
    support = summarize_support(records, split["test_regions"])
    audit = {
        "manifest": str(manifest),
        "split_config": str(split_config),
        "label_quality": records[0].get("taxonomy_label_quality"),
        "support": support,
    }
    (output_dir / "support.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    plot_montage(
        records,
        args.regions_per_class,
        output_dir / "barren_subtypes_montage.png",
    )

    print(f"manifest: {manifest}")
    print(f"label quality: {audit['label_quality']}")
    for scope_name, rows in support.items():
        print(f"\n{scope_name}")
        for class_name in BARREN_CLASSES:
            row = rows[class_name]
            print(
                f"{class_name}: equivalent={row['equivalent_chips']:.1f}, "
                f"present={row['present_chips']}, "
                f">=0.5={row['dominant_or_half_chips']}, "
                f">=0.98={row['pure_98_chips']}"
            )
    print(f"figure: {output_dir / 'barren_subtypes_montage.png'}")


if __name__ == "__main__":
    main()
