"""Summarize E1 chip target distributions from a JSONL manifest."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASS_NAMES = ["vegetation", "soil", "water", "urban"]


def load_records(path: Path) -> List[Dict]:
    records: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def target_array(records: Iterable[Dict]) -> np.ndarray:
    return np.asarray([record["target"] for record in records], dtype=np.float32)


def class_names_from_records(records: List[Dict]) -> List[str]:
    return list(records[0].get("target_names", DEFAULT_CLASS_NAMES))


def format_vector(values, class_names: List[str]) -> str:
    return ", ".join(f"{name}={float(value):.4f}" for name, value in zip(class_names, values))


def summarize_group(name: str, records: List[Dict], thresholds: List[float], class_names: List[str]) -> Dict:
    targets = target_array(records)
    dominant = targets.argmax(axis=1)
    summary = {
        "name": name,
        "n": len(records),
        "mean": targets.mean(axis=0),
        "min": targets.min(axis=0),
        "max": targets.max(axis=0),
        "dominant": Counter(class_names[int(i)] for i in dominant),
        "threshold_counts": {},
        "mixed_counts": {},
    }

    for threshold in thresholds:
        summary["threshold_counts"][threshold] = {
            class_names[i]: int((targets[:, i] >= threshold).sum())
            for i in range(len(class_names))
        }
        n_present = (targets >= threshold).sum(axis=1)
        summary["mixed_counts"][threshold] = Counter(int(v) for v in n_present)

    return summary


def print_summary(summary: Dict, thresholds: List[float], class_names: List[str]):
    print(f"\n[{summary['name']}] n={summary['n']}")
    print("mean:", format_vector(summary["mean"], class_names))
    print("min: ", format_vector(summary["min"], class_names))
    print("max: ", format_vector(summary["max"], class_names))
    print("dominant:", dict(summary["dominant"]))
    for threshold in thresholds:
        print(f">= {threshold:.2f} by class:", summary["threshold_counts"][threshold])
        print(f"classes present >= {threshold:.2f}:", dict(sorted(summary["mixed_counts"][threshold].items())))


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize target distributions in an E1 manifest.")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "processed" / "e1" / "chips.jsonl")
    parser.add_argument("--thresholds", default="0.01,0.10,0.25", help="Comma-separated thresholds")
    return parser.parse_args()


def main():
    args = parse_args()
    thresholds = [float(item.strip()) for item in args.thresholds.split(",") if item.strip()]
    records = load_records(args.manifest)
    class_names = class_names_from_records(records)

    print(f"manifest: {args.manifest}")
    print("classes:", ", ".join(class_names))
    print_summary(summarize_group("all", records, thresholds, class_names), thresholds, class_names)

    by_region: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        by_region[record["region"]].append(record)

    for region in sorted(by_region):
        print_summary(summarize_group(region, by_region[region], thresholds, class_names), thresholds, class_names)


if __name__ == "__main__":
    main()
