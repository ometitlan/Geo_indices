"""Create a reproducible E2 train/validation/test split by region.

The training scripts only need validation_regions and test_regions; this script
also stores audit summaries so the split can be inspected before training.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_MANIFEST = "data/processed/e2/chips_e2_6class.jsonl"
DEFAULT_OUTPUT = "configs/e2/e2_6class_region_split_80_10_10_seed42.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Genera un split reproducible por region completa para E2. "
            "Validation/test quedan fuera de train por region_id."
        )
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.80)
    parser.add_argument("--validation-frac", type=float, default=0.10)
    parser.add_argument("--test-frac", type=float, default=0.10)
    parser.add_argument("--pure-threshold", type=float, default=0.98)
    parser.add_argument("--starts", type=int, default=12)
    parser.add_argument("--search-iterations", type=int, default=60000)
    parser.add_argument(
        "--reuse-regions-from",
        default=None,
        help=(
            "Reusa validation_regions/test_regions de otro split y recalcula "
            "la auditoria para el manifest indicado."
        ),
    )
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_records(path: Path) -> List[Dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def get_class_names(records: Sequence[Dict]) -> List[str]:
    class_names = records[0].get("target_names")
    if not class_names:
        class_names = [f"class_{index}" for index in range(len(records[0]["target"]))]
    expected = list(class_names)
    expected_count = len(expected)
    for index, record in enumerate(records):
        if len(record["target"]) != expected_count:
            raise ValueError(
                f"Target con dimension inconsistente en fila {index}: "
                f"{len(record['target'])} != {expected_count}"
            )
        if "target_names" in record and list(record["target_names"]) != expected:
            raise ValueError(f"target_names inconsistentes en fila {index}")
    return expected


def summarize_regions(
    records: Sequence[Dict],
    class_names: Sequence[str],
    pure_threshold: float,
) -> Dict[str, Dict]:
    grouped: Dict[str, List[np.ndarray]] = defaultdict(list)
    for record in records:
        grouped[record["region"]].append(np.asarray(record["target"], dtype=np.float64))

    summaries = {}
    for region in sorted(grouped):
        targets = np.stack(grouped[region])
        dominant = targets.argmax(axis=1)
        purity = targets.max(axis=1)
        pure = purity >= pure_threshold
        summaries[region] = {
            "chips": int(targets.shape[0]),
            "target_sum": targets.sum(axis=0),
            "target_mean": targets.mean(axis=0),
            "dominant_counts": np.bincount(
                dominant,
                minlength=len(class_names),
            ).astype(np.float64),
            "pure_counts": np.bincount(
                dominant[pure],
                minlength=len(class_names),
            ).astype(np.float64),
            "pure_chips": int(pure.sum()),
        }
    return summaries


def allocate_counts(
    region_count: int,
    train_frac: float,
    validation_frac: float,
    test_frac: float,
) -> Dict[str, int]:
    total = train_frac + validation_frac + test_frac
    if not np.isclose(total, 1.0, atol=1e-8):
        raise ValueError(f"Las fracciones deben sumar 1.0, suman {total}")
    train_count = int(round(region_count * train_frac))
    validation_count = int(round(region_count * validation_frac))
    test_count = region_count - train_count - validation_count
    if min(train_count, validation_count, test_count) <= 0:
        raise ValueError(
            "El split debe dejar al menos una region en train, validation y test"
        )
    return {
        "train": train_count,
        "validation": validation_count,
        "test": test_count,
    }


def build_feature_matrix(
    regions: Sequence[str],
    summaries: Dict[str, Dict],
) -> np.ndarray:
    rows = []
    for region in regions:
        summary = summaries[region]
        rows.append(
            np.concatenate(
                [
                    summary["target_sum"],
                    1.5 * summary["pure_counts"],
                    0.5 * summary["dominant_counts"],
                    np.asarray([summary["chips"]], dtype=np.float64),
                ]
            )
        )
    return np.stack(rows)


def allocate_group_counts(
    groups: Dict[int, List[int]],
    total_needed: int,
) -> Dict[int, int]:
    total_regions = sum(len(indices) for indices in groups.values())
    raw = {
        group: len(indices) * total_needed / total_regions
        for group, indices in groups.items()
    }
    counts = {
        group: min(int(np.floor(value)), len(groups[group]))
        for group, value in raw.items()
    }
    remaining = total_needed - sum(counts.values())
    order = sorted(
        groups,
        key=lambda group: (raw[group] - np.floor(raw[group]), len(groups[group])),
        reverse=True,
    )
    while remaining > 0:
        changed = False
        for group in order:
            if counts[group] < len(groups[group]):
                counts[group] += 1
                remaining -= 1
                changed = True
                if remaining == 0:
                    break
        if not changed:
            raise ValueError("No se pudieron asignar conteos estratificados")
    return counts


def build_initial_assignment(
    summaries: Dict[str, Dict],
    split_counts: Dict[str, int],
    seed: int,
) -> tuple[List[str], np.ndarray, Dict[str, List[int]]]:
    split_names = ["train", "validation", "test"]
    regions = sorted(summaries)
    rng = np.random.default_rng(seed)
    dominant = [
        int(np.argmax(summaries[region]["target_mean"]))
        for region in regions
    ]
    groups: Dict[int, List[int]] = defaultdict(list)
    for index, group in enumerate(dominant):
        groups[group].append(index)
    for indices in groups.values():
        rng.shuffle(indices)

    validation_by_group = allocate_group_counts(groups, split_counts["validation"])
    remaining_groups = {
        group: indices[validation_by_group[group]:]
        for group, indices in groups.items()
    }
    test_by_group = allocate_group_counts(remaining_groups, split_counts["test"])

    split_ids = {"train": 0, "validation": 1, "test": 2}
    assignment = np.zeros(len(regions), dtype=np.int64)
    members = {split: [] for split in split_names}
    for group, indices in groups.items():
        validation_count = validation_by_group[group]
        test_count = test_by_group[group]
        validation_indices = indices[:validation_count]
        test_indices = indices[validation_count: validation_count + test_count]
        train_indices = indices[validation_count + test_count:]
        for index in validation_indices:
            assignment[index] = split_ids["validation"]
            members["validation"].append(index)
        for index in test_indices:
            assignment[index] = split_ids["test"]
            members["test"].append(index)
        for index in train_indices:
            assignment[index] = split_ids["train"]
            members["train"].append(index)

    for split in split_names:
        if len(members[split]) != split_counts[split]:
            raise AssertionError(
                f"Conteo inicial inesperado en {split}: "
                f"{len(members[split])} != {split_counts[split]}"
            )
    return regions, assignment, members


def compute_stats(
    regions: Sequence[str],
    summaries: Dict[str, Dict],
    members: Dict[str, List[int]],
    class_count: int,
) -> Dict[str, Dict]:
    stats = {}
    for split, indices in members.items():
        target_sum = np.zeros(class_count, dtype=np.float64)
        dominant_counts = np.zeros(class_count, dtype=np.float64)
        chips = 0.0
        for index in indices:
            summary = summaries[regions[index]]
            target_sum += summary["target_sum"]
            dominant_counts += summary["dominant_counts"]
            chips += summary["chips"]
        stats[split] = {
            "target_sum": target_sum,
            "dominant_counts": dominant_counts,
            "chips": chips,
            "regions": len(indices),
        }
    return stats


def split_objective(
    stats: Dict[str, Dict],
    split_counts: Dict[str, int],
    total_regions: int,
    total_chips: float,
    global_target_mean: np.ndarray,
    global_dominant_mean: np.ndarray,
) -> float:
    score = 0.0
    for split, split_stats in stats.items():
        chips = max(float(split_stats["chips"]), 1.0)
        target_fraction = split_counts[split] / total_regions
        chip_error = abs(chips / total_chips - target_fraction)
        target_error = float(
            np.mean(np.abs(split_stats["target_sum"] / chips - global_target_mean))
        )
        dominant_error = float(
            np.mean(
                np.abs(split_stats["dominant_counts"] / chips - global_dominant_mean)
            )
        )
        split_weight = 2.0 if split in {"validation", "test"} else 1.0
        score += split_weight * (
            6.0 * chip_error + 2.0 * target_error + 0.5 * dominant_error
        )
    return score


def array_objective(
    target_sums: np.ndarray,
    dominant_counts: np.ndarray,
    chips: np.ndarray,
    split_counts: Dict[str, int],
    total_regions: int,
    total_chips: float,
    global_target_mean: np.ndarray,
    global_dominant_mean: np.ndarray,
) -> float:
    split_names = ["train", "validation", "test"]
    score = 0.0
    for split_index, split in enumerate(split_names):
        split_chips = max(float(chips[split_index]), 1.0)
        target_fraction = split_counts[split] / total_regions
        chip_error = abs(split_chips / total_chips - target_fraction)
        target_error = float(
            np.mean(np.abs(target_sums[split_index] / split_chips - global_target_mean))
        )
        dominant_error = float(
            np.mean(
                np.abs(
                    dominant_counts[split_index] / split_chips
                    - global_dominant_mean
                )
            )
        )
        split_weight = 2.0 if split in {"validation", "test"} else 1.0
        score += split_weight * (
            6.0 * chip_error + 2.0 * target_error + 0.5 * dominant_error
        )
    return score


def improve_assignment(
    regions: Sequence[str],
    summaries: Dict[str, Dict],
    split_counts: Dict[str, int],
    assignment: np.ndarray,
    members: Dict[str, List[int]],
    seed: int,
    iterations: int,
) -> tuple[np.ndarray, Dict[str, List[int]], float]:
    split_names = ["train", "validation", "test"]
    class_count = len(next(iter(summaries.values()))["target_sum"])
    total_regions = len(regions)
    total_chips = float(sum(summary["chips"] for summary in summaries.values()))
    global_target_mean = sum(
        (summary["target_sum"] for summary in summaries.values()),
        start=np.zeros(class_count, dtype=np.float64),
    ) / total_chips
    global_dominant_mean = sum(
        (summary["dominant_counts"] for summary in summaries.values()),
        start=np.zeros(class_count, dtype=np.float64),
    ) / total_chips

    rng = np.random.default_rng(seed)
    split_names = ["train", "validation", "test"]
    split_ids = {split: index for index, split in enumerate(split_names)}
    target_sums = np.zeros((len(split_names), class_count), dtype=np.float64)
    dominant_counts = np.zeros((len(split_names), class_count), dtype=np.float64)
    chips = np.zeros(len(split_names), dtype=np.float64)
    for split in split_names:
        split_index = split_ids[split]
        for region_index in members[split]:
            summary = summaries[regions[region_index]]
            target_sums[split_index] += summary["target_sum"]
            dominant_counts[split_index] += summary["dominant_counts"]
            chips[split_index] += summary["chips"]

    best_score = array_objective(
        target_sums,
        dominant_counts,
        chips,
        split_counts,
        total_regions,
        total_chips,
        global_target_mean,
        global_dominant_mean,
    )
    current_score = best_score

    pair_choices = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for _ in range(iterations):
        left, right = pair_choices[int(rng.integers(0, len(pair_choices)))]
        left_position = int(rng.integers(0, len(members[left])))
        right_position = int(rng.integers(0, len(members[right])))
        left_index = members[left][left_position]
        right_index = members[right][right_position]
        left_split_id = split_ids[left]
        right_split_id = split_ids[right]
        left_summary = summaries[regions[left_index]]
        right_summary = summaries[regions[right_index]]

        candidate_target_sums = target_sums.copy()
        candidate_dominant_counts = dominant_counts.copy()
        candidate_chips = chips.copy()
        candidate_target_sums[left_split_id] += (
            right_summary["target_sum"] - left_summary["target_sum"]
        )
        candidate_target_sums[right_split_id] += (
            left_summary["target_sum"] - right_summary["target_sum"]
        )
        candidate_dominant_counts[left_split_id] += (
            right_summary["dominant_counts"] - left_summary["dominant_counts"]
        )
        candidate_dominant_counts[right_split_id] += (
            left_summary["dominant_counts"] - right_summary["dominant_counts"]
        )
        candidate_chips[left_split_id] += right_summary["chips"] - left_summary["chips"]
        candidate_chips[right_split_id] += left_summary["chips"] - right_summary["chips"]

        candidate_score = array_objective(
            candidate_target_sums,
            candidate_dominant_counts,
            candidate_chips,
            split_counts,
            total_regions,
            total_chips,
            global_target_mean,
            global_dominant_mean,
        )
        if candidate_score < current_score:
            members[left][left_position] = right_index
            members[right][right_position] = left_index
            target_sums = candidate_target_sums
            dominant_counts = candidate_dominant_counts
            chips = candidate_chips
            assignment[left_index], assignment[right_index] = (
                assignment[right_index],
                assignment[left_index],
            )
            current_score = candidate_score
            best_score = min(best_score, current_score)

    return assignment, members, best_score


def assign_splits(
    summaries: Dict[str, Dict],
    split_counts: Dict[str, int],
    seed: int,
    starts: int,
    search_iterations: int,
) -> Dict[str, List[str]]:
    best = None
    for start in range(starts):
        regions, assignment, members = build_initial_assignment(
            summaries,
            split_counts,
            seed + start,
        )
        assignment, members, score = improve_assignment(
            regions,
            summaries,
            split_counts,
            assignment,
            members,
            seed + 1009 * (start + 1),
            search_iterations,
        )
        if best is None or score < best[0]:
            best = (score, regions, assignment.copy(), {k: list(v) for k, v in members.items()})

    if best is None:
        raise RuntimeError("No se pudo construir ningun split")
    _score, regions, _assignment, members = best
    assignments = {
        split: sorted(regions[index] for index in indices)
        for split, indices in members.items()
    }
    flattened = [region for split in ("train", "validation", "test") for region in assignments[split]]
    if len(flattened) != len(set(flattened)):
        raise AssertionError("Hay regiones duplicadas entre splits")
    if set(flattened) != set(regions):
        raise AssertionError("No se asignaron todas las regiones")
    return assignments


def split_summary(
    regions: Sequence[str],
    summaries: Dict[str, Dict],
    class_names: Sequence[str],
    total_regions: int,
    total_chips: int,
) -> Dict:
    target_sum = sum(
        (summaries[region]["target_sum"] for region in regions),
        start=np.zeros(len(class_names), dtype=np.float64),
    )
    dominant_counts = sum(
        (summaries[region]["dominant_counts"] for region in regions),
        start=np.zeros(len(class_names), dtype=np.float64),
    )
    pure_counts = sum(
        (summaries[region]["pure_counts"] for region in regions),
        start=np.zeros(len(class_names), dtype=np.float64),
    )
    chips = int(sum(summaries[region]["chips"] for region in regions))
    return {
        "region_count": len(regions),
        "region_fraction": float(len(regions) / total_regions),
        "chips": chips,
        "chip_fraction": float(chips / total_chips),
        "mean_target": {
            name: float(target_sum[index] / chips)
            for index, name in enumerate(class_names)
        },
        "dominant_chip_count": {
            name: int(dominant_counts[index])
            for index, name in enumerate(class_names)
        },
        "pure_98_chip_count": {
            name: int(pure_counts[index])
            for index, name in enumerate(class_names)
        },
    }


def build_payload(
    records: Sequence[Dict],
    manifest_path: Path,
    assignments: Dict[str, List[str]],
    summaries: Dict[str, Dict],
    class_names: Sequence[str],
    args: argparse.Namespace,
) -> Dict:
    total_regions = len(summaries)
    total_chips = len(records)
    split_audit = {
        split: split_summary(
            assignments[split],
            summaries,
            class_names,
            total_regions,
            total_chips,
        )
        for split in ("train", "validation", "test")
    }
    name = args.name
    if name is None:
        name = (
            f"e2_region_split_{int(args.train_frac * 100):02d}_"
            f"{int(args.validation_frac * 100):02d}_"
            f"{int(args.test_frac * 100):02d}_seed{args.seed}"
        )

    return {
        "name": name,
        "status": (
            "region_holdout_reused_assignment"
            if args.reuse_regions_from
            else "region_holdout_80_10_10"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "reused_regions_from": args.reuse_regions_from,
        "seed": args.seed,
        "split_unit": "region",
        "target_region_fraction": {
            "train": args.train_frac,
            "validation": args.validation_frac,
            "test": args.test_frac,
        },
        "class_names": list(class_names),
        "split_audit": split_audit,
        "split_algorithm": {
            "name": "stratified_initialization_plus_local_swap_search",
            "balanced_on": [
                "soft_target_sum",
                "pure_chip_counts_ge_threshold",
                "dominant_chip_counts",
                "chip_count",
            ],
            "pure_threshold": args.pure_threshold,
            "starts": args.starts,
            "search_iterations_per_start": args.search_iterations,
        },
        "train_regions": assignments["train"],
        "validation_regions": assignments["validation"],
        "test_regions": assignments["test"],
    }


def main() -> None:
    args = parse_args()
    manifest_path = resolve_path(args.manifest)
    output_path = resolve_path(args.output)
    records = load_records(manifest_path)
    class_names = get_class_names(records)
    summaries = summarize_regions(records, class_names, args.pure_threshold)
    if args.reuse_regions_from:
        template_path = resolve_path(args.reuse_regions_from)
        template = json.loads(template_path.read_text(encoding="utf-8"))
        validation = set(template["validation_regions"])
        test = set(template["test_regions"])
        overlap = validation & test
        if overlap:
            raise ValueError(f"Template con regiones repetidas: {sorted(overlap)}")
        known = set(summaries)
        unknown = (validation | test) - known
        if unknown:
            raise ValueError(f"Template con regiones desconocidas: {sorted(unknown)}")
        assignments = {
            "validation": sorted(validation),
            "test": sorted(test),
            "train": sorted(known - validation - test),
        }
    else:
        split_counts = allocate_counts(
            len(summaries),
            args.train_frac,
            args.validation_frac,
            args.test_frac,
        )
        assignments = assign_splits(
            summaries,
            split_counts,
            args.seed,
            args.starts,
            args.search_iterations,
        )
    payload = build_payload(
        records,
        manifest_path,
        assignments,
        summaries,
        class_names,
        args,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    print(f"Split escrito: {output_path}")
    for split in ("train", "validation", "test"):
        audit = payload["split_audit"][split]
        print(
            f"{split}: {audit['region_count']} regiones "
            f"({audit['region_fraction']:.1%}), "
            f"{audit['chips']} chips ({audit['chip_fraction']:.1%})"
        )
        mean = audit["mean_target"]
        print(
            "  target medio: "
            + ", ".join(f"{name}={mean[name]:.3f}" for name in class_names)
        )


if __name__ == "__main__":
    main()
