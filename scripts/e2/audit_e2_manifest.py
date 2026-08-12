"""Audit class support and geographic splits in an E2 manifest."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Dict, Iterable, List, Set

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "e2" / "chips_e2_6class.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "e2" / "e2_6class_manifest_audit.json"


def parse_regions(raw: str) -> Set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def load_records(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def summarize_records(records: List[Dict], class_names: List[str]) -> Dict:
    targets = np.asarray([record["target"] for record in records], dtype=np.float64)
    dominant = targets.argmax(axis=1)
    valid_ratios = np.asarray(
        [record.get("valid_ratio", 1.0) for record in records],
        dtype=np.float64,
    )

    classes = {}
    for index, class_name in enumerate(class_names):
        values = targets[:, index]
        classes[class_name] = {
            "mean": float(values.mean()),
            "equivalent_chips": float(values.sum()),
            "dominant_chips": int((dominant == index).sum()),
            "present_10pct_chips": int((values >= 0.10).sum()),
            "pure_80pct_chips": int((values >= 0.80).sum()),
        }

    return {
        "chips": len(records),
        "regions": len({record["region"] for record in records}),
        "classes": classes,
        "valid_ratio": {
            "min": float(valid_ratios.min()),
            "mean": float(valid_ratios.mean()),
            "p05": float(np.quantile(valid_ratios, 0.05)),
        },
        "max_target": {
            "ge_50pct_chips": int((targets.max(axis=1) >= 0.50).sum()),
            "ge_80pct_chips": int((targets.max(axis=1) >= 0.80).sum()),
            "ge_90pct_chips": int((targets.max(axis=1) >= 0.90).sum()),
        },
    }


def expected_group(region: str) -> List[str]:
    if region.startswith("soil_"):
        return ["barren"]
    if region.startswith("water_"):
        return ["water"]
    if region.startswith("urban_"):
        return ["urban"]
    if region.startswith("vegetation_"):
        return ["tree", "low_vegetation", "crop"]
    return []


def audit_region_names(records: List[Dict], class_names: List[str]) -> List[Dict]:
    by_region: Dict[str, List[List[float]]] = defaultdict(list)
    for record in records:
        by_region[record["region"]].append(record["target"])

    results = []
    for region, values in sorted(by_region.items()):
        expected = expected_group(region)
        if not expected:
            continue

        mean = np.asarray(values, dtype=np.float64).mean(axis=0)
        expected_indices = [class_names.index(name) for name in expected]
        competing_indices = [
            index for index in range(len(class_names)) if index not in expected_indices
        ]
        expected_fraction = float(mean[expected_indices].sum())
        strongest_competitor = float(mean[competing_indices].max())
        matches_name = expected_fraction >= 0.50 and expected_fraction >= strongest_competitor
        results.append(
            {
                "region": region,
                "expected_group": expected,
                "matches_name": matches_name,
                "expected_fraction": expected_fraction,
                "strongest_competitor": strongest_competitor,
                "dominant_class": class_names[int(mean.argmax())],
                "mean_target": {
                    name: float(mean[index])
                    for index, name in enumerate(class_names)
                },
            }
        )
    return results


def select_records(records: Iterable[Dict], regions: Set[str]) -> List[Dict]:
    return [record for record in records if record["region"] in regions]


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit an E2 multiclass manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-regions", default="")
    parser.add_argument("--test-regions", default="")
    args = parser.parse_args()

    records = load_records(args.manifest)
    class_names = list(records[0]["target_names"])
    known_regions = {record["region"] for record in records}
    val_regions = parse_regions(args.val_regions)
    test_regions = parse_regions(args.test_regions)

    overlap = val_regions & test_regions
    if overlap:
        raise ValueError(f"Regiones repetidas en val/test: {sorted(overlap)}")
    unknown = (val_regions | test_regions) - known_regions
    if unknown:
        raise ValueError(f"Regiones desconocidas: {sorted(unknown)}")

    name_audit = audit_region_names(records, class_names)
    report = {
        "manifest": str(args.manifest),
        "class_names": class_names,
        "all": summarize_records(records, class_names),
        "region_name_audit": {
            "checked": len(name_audit),
            "matches": sum(item["matches_name"] for item in name_audit),
            "mismatches": sum(not item["matches_name"] for item in name_audit),
            "regions": name_audit,
        },
    }

    if val_regions or test_regions:
        train_regions = known_regions - val_regions - test_regions
        report["splits"] = {
            "train": summarize_records(
                select_records(records, train_regions),
                class_names,
            ),
            "validation": summarize_records(
                select_records(records, val_regions),
                class_names,
            ),
            "test": summarize_records(
                select_records(records, test_regions),
                class_names,
            ),
            "val_regions": sorted(val_regions),
            "test_regions": sorted(test_regions),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"manifest: {args.manifest}")
    print(f"chips: {report['all']['chips']}")
    print(f"regions: {report['all']['regions']}")
    print("dominant chips:")
    for class_name in class_names:
        value = report["all"]["classes"][class_name]["dominant_chips"]
        print(f"  {class_name}: {value}")
    print(
        "region name audit: "
        f"{report['region_name_audit']['matches']} match, "
        f"{report['region_name_audit']['mismatches']} mixed/mismatch"
    )
    if "splits" in report:
        for split_name in ("train", "validation", "test"):
            split = report["splits"][split_name]
            dominant = Counter(
                {
                    name: values["dominant_chips"]
                    for name, values in split["classes"].items()
                }
            )
            print(
                f"{split_name}: chips={split['chips']} regions={split['regions']} "
                f"dominant={dict(dominant)}"
            )
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
