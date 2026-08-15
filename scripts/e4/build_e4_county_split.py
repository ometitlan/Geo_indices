"""Build the definitive county-grouped split for the full E4 NAIP dataset.

The split is intentionally created after frozen DINOv3 feature extraction.
No model is fitted here. Every county, and therefore every tract in that
county, is assigned wholly to train, validation, or test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = (
    PROJECT_ROOT / "data/processed/e4/naip_feature_dataset_2017_2022"
)
DEFAULT_FEATURE_DIR = (
    PROJECT_ROOT
    / "data/processed/e4/features/naip_2017_2022_dinov3_vits14_pooler"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/processed/e4/naip_county_split_seed42"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/e4/e4_naip_county_split_seed42.json"
SPLIT_NAMES = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Crea un split 80/10/10 por condado para los 694 tractos E4 y "
            "audita fuga geográfica y balance."
        )
    )
    parser.add_argument(
        "--tracts", type=Path, default=DEFAULT_DATASET_DIR / "tracts.csv"
    )
    parser.add_argument(
        "--chips", type=Path, default=DEFAULT_DATASET_DIR / "chips.jsonl"
    )
    parser.add_argument(
        "--feature-metadata", type=Path, default=DEFAULT_FEATURE_DIR / "metadata.json"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-frac", type=float, default=0.80)
    parser.add_argument("--validation-frac", type=float, default=0.10)
    parser.add_argument("--test-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--starts", type=int, default=4000)
    parser.add_argument("--local-iterations", type=int, default=30000)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def objective(
    totals: np.ndarray,
    targets: np.ndarray,
    dimension_weights: np.ndarray,
) -> float:
    scale = np.maximum(targets, 1.0)
    residual = (totals - targets) / scale
    return float(np.sum(residual * residual * dimension_weights[None, :]))


def optimize_split(
    vectors: np.ndarray,
    fractions: np.ndarray,
    dimension_weights: np.ndarray,
    seed: int,
    starts: int,
    local_iterations: int,
) -> tuple[np.ndarray, float]:
    """Use reproducible random multistart followed by improving local moves."""
    if vectors.shape[0] < len(SPLIT_NAMES):
        raise ValueError("Se necesitan al menos tres condados para crear el split.")

    rng = np.random.default_rng(seed)
    targets = fractions[:, None] * vectors.sum(axis=0, keepdims=True)
    best_assignment: np.ndarray | None = None
    best_score = math.inf

    for _ in range(starts):
        assignment = rng.choice(3, size=len(vectors), p=fractions)
        if np.unique(assignment).size != 3:
            continue
        totals = np.vstack(
            [vectors[assignment == split].sum(axis=0) for split in range(3)]
        )
        score = objective(totals, targets, dimension_weights)
        if score < best_score:
            best_assignment = assignment.copy()
            best_score = score

    if best_assignment is None:
        raise RuntimeError("No se pudo inicializar un split con tres partes no vacías.")

    assignment = best_assignment
    totals = np.vstack(
        [vectors[assignment == split].sum(axis=0) for split in range(3)]
    )
    score = objective(totals, targets, dimension_weights)

    for _ in range(local_iterations):
        index = int(rng.integers(len(vectors)))
        old_split = int(assignment[index])
        if int(np.sum(assignment == old_split)) <= 1:
            continue
        new_split = int(rng.choice([split for split in range(3) if split != old_split]))
        candidate = totals.copy()
        candidate[old_split] -= vectors[index]
        candidate[new_split] += vectors[index]
        candidate_score = objective(candidate, targets, dimension_weights)
        if candidate_score + 1e-12 < score:
            assignment[index] = new_split
            totals = candidate
            score = candidate_score

    # County swaps can improve a solution that is locally optimal for moves.
    for _ in range(local_iterations):
        left, right = rng.integers(len(vectors), size=2)
        left = int(left)
        right = int(right)
        left_split = int(assignment[left])
        right_split = int(assignment[right])
        if left == right or left_split == right_split:
            continue
        candidate = totals.copy()
        candidate[left_split] += vectors[right] - vectors[left]
        candidate[right_split] += vectors[left] - vectors[right]
        candidate_score = objective(candidate, targets, dimension_weights)
        if candidate_score + 1e-12 < score:
            assignment[left], assignment[right] = right_split, left_split
            totals = candidate
            score = candidate_score

    return assignment, score


def poverty_summary(values: pd.Series) -> dict[str, float]:
    return {
        "min": float(values.min()),
        "q25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "q75": float(values.quantile(0.75)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
    }


def audit_split(
    table: pd.DataFrame,
    fractions: dict[str, float],
    bin_count: int,
) -> dict[str, Any]:
    total_tracts = len(table)
    total_chips = int(table["chip_count"].sum())
    result: dict[str, Any] = {}
    for split in SPLIT_NAMES:
        frame = table.loc[table["split"] == split]
        states = sorted(frame["state_fips"].unique().tolist())
        result[split] = {
            "target_fraction": fractions[split],
            "county_count": int(frame["county_geoid"].nunique()),
            "state_count": len(states),
            "states": states,
            "tract_count": int(len(frame)),
            "tract_fraction": float(len(frame) / total_tracts),
            "chip_count": int(frame["chip_count"].sum()),
            "chip_fraction": float(frame["chip_count"].sum() / total_chips),
            "poverty_decile_counts": {
                str(value): int((frame["poverty_decile"] == value).sum())
                for value in range(bin_count)
            },
            "poverty_rate": poverty_summary(frame["poverty_rate"]),
            "naip_year_counts": {
                str(key): int(value)
                for key, value in sorted(Counter(frame["naip_year"]).items())
            },
        }
    return result


def main() -> None:
    args = parse_args()
    tract_path = resolve(args.tracts)
    chip_path = resolve(args.chips)
    feature_metadata_path = resolve(args.feature_metadata)
    output_dir = resolve(args.output_dir)
    config_path = resolve(args.split_config)

    fractions = {
        "train": float(args.train_frac),
        "validation": float(args.validation_frac),
        "test": float(args.test_frac),
    }
    fraction_values = np.asarray(list(fractions.values()), dtype=np.float64)
    if np.any(fraction_values <= 0) or not np.isclose(fraction_values.sum(), 1.0):
        raise ValueError("Las fracciones deben ser positivas y sumar 1.")

    table = pd.read_csv(
        tract_path,
        dtype={
            "tract_geoid": str,
            "state_fips": str,
            "county_fips": str,
            "county_geoid": str,
        },
    )
    required = {
        "tract_geoid",
        "state_fips",
        "county_fips",
        "county_geoid",
        "poverty_rate",
        "universe_population",
        "naip_year",
        "chip_count",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Faltan columnas en tracts.csv: {sorted(missing)}")
    if table["tract_geoid"].duplicated().any():
        raise ValueError("tracts.csv contiene tract_geoid duplicados.")
    if table[list(required)].isna().any().any():
        raise ValueError("tracts.csv contiene valores faltantes en columnas obligatorias.")

    table["tract_geoid"] = table["tract_geoid"].str.zfill(11)
    table["state_fips"] = table["state_fips"].str.zfill(2)
    table["county_fips"] = table["county_fips"].str.zfill(3)
    table["county_geoid"] = table["county_geoid"].str.zfill(5)
    expected_counties = table["state_fips"] + table["county_fips"]
    if not expected_counties.equals(table["county_geoid"]):
        raise ValueError("county_geoid no coincide con state_fips + county_fips.")

    manifest_hash = sha256(chip_path)
    feature_metadata = json.loads(feature_metadata_path.read_text(encoding="utf-8"))
    if feature_metadata.get("e4_manifest_sha256") != manifest_hash:
        raise ValueError(
            "Los embeddings no corresponden al manifiesto de chips solicitado."
        )
    expected_rows = int(feature_metadata["feature_shape"][0])

    manifest_counts: Counter[str] = Counter()
    manifest_rows = 0
    with chip_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            manifest_counts[str(row["tract_geoid"]).zfill(11)] += 1
            manifest_rows += 1
    if manifest_rows != expected_rows:
        raise ValueError(
            f"El manifiesto tiene {manifest_rows} filas y el cache {expected_rows}."
        )
    table_counts = dict(zip(table["tract_geoid"], table["chip_count"].astype(int)))
    if dict(manifest_counts) != table_counts:
        raise ValueError("Los conteos de chips por tracto no coinciden entre tablas.")

    table["poverty_decile"] = pd.qcut(
        table["poverty_rate"], q=10, labels=False, duplicates="drop"
    ).astype(int)
    bin_count = int(table["poverty_decile"].max()) + 1
    state_ids = sorted(table["state_fips"].unique())
    county_ids = sorted(table["county_geoid"].unique())

    vectors: list[list[float]] = []
    for county in county_ids:
        frame = table.loc[table["county_geoid"] == county]
        vector = [
            1.0,
            float(len(frame)),
            float(frame["chip_count"].sum()),
            float(frame["poverty_rate"].sum()),
            float(frame["universe_population"].sum()),
        ]
        vector.extend(
            float((frame["poverty_decile"] == value).sum())
            for value in range(bin_count)
        )
        state = str(frame["state_fips"].iloc[0])
        vector.extend(float(state == state_id) for state_id in state_ids)
        vectors.append(vector)

    dimension_weights = np.asarray(
        [1.0, 8.0, 4.0, 2.0, 1.0]
        + [2.0] * bin_count
        + [0.20] * len(state_ids),
        dtype=np.float64,
    )
    assignment, score = optimize_split(
        vectors=np.asarray(vectors, dtype=np.float64),
        fractions=fraction_values,
        dimension_weights=dimension_weights,
        seed=args.seed,
        starts=args.starts,
        local_iterations=args.local_iterations,
    )
    county_split = {
        county: SPLIT_NAMES[int(split)]
        for county, split in zip(county_ids, assignment)
    }
    table["split"] = table["county_geoid"].map(county_split)

    county_leakage = int(table.groupby("county_geoid")["split"].nunique().gt(1).sum())
    tract_leakage = int(table.groupby("tract_geoid")["split"].nunique().gt(1).sum())
    if county_leakage or tract_leakage:
        raise AssertionError("Se detectó fuga geográfica en el split generado.")
    if set(table["tract_geoid"]) != set(manifest_counts):
        raise AssertionError("Tractos distintos entre la tabla y el manifiesto.")

    split_audit = audit_split(table, fractions, bin_count)
    config: dict[str, Any] = {
        "format_version": 1,
        "name": f"e4_naip_county_split_seed{args.seed}",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Fixed geographic split for tract-level poverty prediction from "
            "aggregated frozen DINOv3 features."
        ),
        "seed": int(args.seed),
        "sources": {
            "tract_table": relative(tract_path),
            "tract_table_sha256": sha256(tract_path),
            "chip_manifest": relative(chip_path),
            "chip_manifest_sha256": manifest_hash,
            "feature_metadata": relative(feature_metadata_path),
            "feature_metadata_sha256": sha256(feature_metadata_path),
            "feature_shape": feature_metadata["feature_shape"],
            "feature_dtype": feature_metadata["feature_dtype"],
            "target": "ACS 2022 poverty_rate already recorded in the tract table",
        },
        "split_unit": "county_geoid",
        "target_fraction": fractions,
        "optimization": {
            "name": "random_multistart_plus_local_county_moves_and_swaps",
            "starts": int(args.starts),
            "local_move_iterations": int(args.local_iterations),
            "local_swap_iterations": int(args.local_iterations),
            "objective_score": score,
            "poverty_bins": bin_count,
            "balanced_on": [
                "county_count",
                "tract_count",
                "chip_count",
                "poverty_rate_sum",
                "universe_population_sum",
                "poverty_rate_decile_counts",
                "state_counties_soft_constraint",
            ],
        },
        "counts": {
            "tracts": int(len(table)),
            "chips": manifest_rows,
            "counties": len(county_ids),
            "states": len(state_ids),
        },
        "leakage_checks": {
            "tracts_in_multiple_splits": tract_leakage,
            "counties_in_multiple_splits": county_leakage,
        },
        "split_audit": split_audit,
        "county_assignment": {
            split: sorted(
                county for county, assigned in county_split.items() if assigned == split
            )
            for split in SPLIT_NAMES
        },
        "tract_assignment": {
            split: sorted(table.loc[table["split"] == split, "tract_geoid"].tolist())
            for split in SPLIT_NAMES
        },
        "protocol_notes": [
            "The legacy split column was not used to create this assignment.",
            "Frozen DINOv3 extraction preceded the split and did not fit dataset labels.",
            "Feature normalization and target normalization must be fit on train only.",
            "Validation is for model selection; test remains untouched until final evaluation.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_table = output_dir / "tracts.csv"
    table.sort_values(["split", "county_geoid", "tract_geoid"]).to_csv(
        output_table, index=False
    )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"[output] {relative(output_table)}")
    print(f"[output] {relative(config_path)}")
    print(json.dumps(split_audit, indent=2, ensure_ascii=False))
    print(json.dumps(config["leakage_checks"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
