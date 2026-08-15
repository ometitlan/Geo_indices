"""Aggregate full E4 chip embeddings into one mean+std vector per tract.

The output contains raw tract-level features. Normalization parameters are
stored separately and are fitted exclusively on the training tracts from the
fixed county-grouped split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = (
    PROJECT_ROOT / "data/processed/e4/naip_feature_dataset_2017_2022"
)
DEFAULT_CHIP_FEATURE_DIR = (
    PROJECT_ROOT
    / "data/processed/e4/features/naip_2017_2022_dinov3_vits14_pooler"
)
DEFAULT_SPLIT_TABLE = (
    PROJECT_ROOT / "data/processed/e4/naip_county_split_seed42/tracts.csv"
)
DEFAULT_SPLIT_CONFIG = (
    PROJECT_ROOT / "configs/e4/e4_naip_county_split_seed42.json"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/e4/features/naip_2017_2022_dinov3_mean_std_seed42"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chip-manifest", type=Path, default=DEFAULT_DATASET_DIR / "chips.jsonl"
    )
    parser.add_argument("--chip-feature-dir", type=Path, default=DEFAULT_CHIP_FEATURE_DIR)
    parser.add_argument("--split-table", type=Path, default=DEFAULT_SPLIT_TABLE)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reemplaza las salidas derivadas si ya existen.",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(path.stem + ".tmp.npy")
    np.save(temporary, array, allow_pickle=False)
    temporary.replace(path)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def summary(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
    }


def main() -> None:
    args = parse_args()
    manifest_path = resolve(args.chip_manifest)
    chip_feature_dir = resolve(args.chip_feature_dir)
    chip_feature_path = chip_feature_dir / "features.npy"
    chip_metadata_path = chip_feature_dir / "metadata.json"
    split_table_path = resolve(args.split_table)
    split_config_path = resolve(args.split_config)
    output_dir = resolve(args.output_dir)
    output_feature_path = output_dir / "features.npy"
    output_table_path = output_dir / "tracts.csv"
    normalization_path = output_dir / "train_normalization.npz"
    output_metadata_path = output_dir / "metadata.json"
    outputs = (
        output_feature_path,
        output_table_path,
        normalization_path,
        output_metadata_path,
    )

    for path in (
        manifest_path,
        chip_feature_path,
        chip_metadata_path,
        split_table_path,
        split_config_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if any(path.exists() for path in outputs) and not args.overwrite:
        raise FileExistsError(
            f"Ya existen salidas en {output_dir}; usa --overwrite para regenerarlas."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_hash = sha256(manifest_path)
    chip_metadata = json.loads(chip_metadata_path.read_text(encoding="utf-8"))
    if chip_metadata.get("e4_manifest_sha256") != manifest_hash:
        raise ValueError("El cache de chips no corresponde al manifiesto canónico.")

    chip_features = np.load(chip_feature_path, mmap_mode="r", allow_pickle=False)
    expected_shape = tuple(chip_metadata.get("feature_shape", []))
    if tuple(chip_features.shape) != expected_shape:
        raise ValueError(
            f"Shape del cache distinta de metadata: {chip_features.shape} != {expected_shape}"
        )
    if chip_features.ndim != 2:
        raise ValueError("Se esperaba una matriz 2D de embeddings por chip.")

    split_table = pd.read_csv(
        split_table_path,
        dtype={
            "tract_geoid": str,
            "state_fips": str,
            "county_fips": str,
            "county_geoid": str,
        },
    )
    required = {
        "tract_geoid",
        "county_geoid",
        "poverty_rate",
        "chip_count",
        "split",
    }
    missing = required - set(split_table.columns)
    if missing:
        raise ValueError(f"Faltan columnas en la tabla del split: {sorted(missing)}")
    split_table["tract_geoid"] = split_table["tract_geoid"].str.zfill(11)
    split_table["county_geoid"] = split_table["county_geoid"].str.zfill(5)
    if split_table["tract_geoid"].duplicated().any():
        raise ValueError("La tabla del split contiene tractos duplicados.")
    if set(split_table["split"]) != {"train", "validation", "test"}:
        raise ValueError("La tabla no contiene exactamente train, validation y test.")
    if split_table.groupby("county_geoid")["split"].nunique().max() != 1:
        raise ValueError("La tabla del split comparte algún condado entre partes.")

    split_config = json.loads(split_config_path.read_text(encoding="utf-8"))
    configured_tracts = {
        split: {str(value).zfill(11) for value in values}
        for split, values in split_config["tract_assignment"].items()
    }
    for split, values in configured_tracts.items():
        table_values = set(
            split_table.loc[split_table["split"] == split, "tract_geoid"]
        )
        if values != table_values:
            raise ValueError(f"La tabla y la configuración discrepan para split={split}.")

    chip_indices: dict[str, list[int]] = defaultdict(list)
    sample_ids: set[str] = set()
    manifest_rows = 0
    with manifest_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row["sample_id"])
            if sample_id in sample_ids:
                raise ValueError(f"sample_id duplicado: {sample_id}")
            sample_ids.add(sample_id)
            chip_indices[str(row["tract_geoid"]).zfill(11)].append(manifest_rows)
            manifest_rows += 1
    if manifest_rows != chip_features.shape[0]:
        raise ValueError(
            f"Filas incompatibles: manifiesto={manifest_rows}, features={chip_features.shape[0]}"
        )
    if set(chip_indices) != set(split_table["tract_geoid"]):
        raise ValueError("Los tractos del manifiesto y del split son distintos.")

    table = split_table.sort_values("tract_geoid").reset_index(drop=True).copy()
    table.insert(0, "feature_row", np.arange(len(table), dtype=np.int64))
    chip_dim = int(chip_features.shape[1])
    tract_features = np.empty((len(table), chip_dim * 2), dtype=np.float32)
    for output_row, tract in table.iterrows():
        geoid = str(tract["tract_geoid"])
        indices = np.asarray(chip_indices[geoid], dtype=np.int64)
        declared = int(tract["chip_count"])
        if indices.size != declared:
            raise ValueError(
                f"chip_count inconsistente en {geoid}: {indices.size} != {declared}"
            )
        values = np.asarray(chip_features[indices], dtype=np.float32)
        tract_features[output_row, :chip_dim] = values.mean(axis=0, dtype=np.float64)
        tract_features[output_row, chip_dim:] = values.std(
            axis=0, ddof=0, dtype=np.float64
        )

    if not np.isfinite(tract_features).all():
        raise ValueError("Las features agregadas contienen NaN o infinito.")
    if np.any(tract_features[:, chip_dim:] < 0):
        raise ValueError("Se encontró una desviación estándar negativa.")

    train_mask = table["split"].eq("train").to_numpy()
    train_features = tract_features[train_mask]
    feature_mean = train_features.mean(axis=0, dtype=np.float64).astype(np.float32)
    feature_scale_raw = train_features.std(axis=0, ddof=0, dtype=np.float64)
    near_constant = feature_scale_raw <= 1e-8
    feature_scale = np.where(near_constant, 1.0, feature_scale_raw).astype(np.float32)
    train_targets = table.loc[train_mask, "poverty_rate"].to_numpy(dtype=np.float64)
    target_mean = np.asarray([train_targets.mean()], dtype=np.float32)
    target_scale_value = float(train_targets.std(ddof=0))
    if target_scale_value <= 0:
        raise ValueError("La tasa de pobreza de train no tiene variación.")
    target_scale = np.asarray([target_scale_value], dtype=np.float32)

    atomic_save_npy(output_feature_path, tract_features)
    temporary_table = output_table_path.with_name("tracts.tmp.csv")
    table.to_csv(temporary_table, index=False)
    temporary_table.replace(output_table_path)
    atomic_save_npz(
        normalization_path,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_mean=target_mean,
        target_scale=target_scale,
    )

    chip_counts = np.asarray([len(chip_indices[value]) for value in table["tract_geoid"]])
    mean_norms = np.linalg.norm(tract_features[:, :chip_dim], axis=1)
    std_norms = np.linalg.norm(tract_features[:, chip_dim:], axis=1)
    metadata: dict[str, Any] = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "raw tract-level mean+std features with train-only normalization",
        "sources": {
            "chip_manifest": relative(manifest_path),
            "chip_manifest_sha256": manifest_hash,
            "chip_features": relative(chip_feature_path),
            "chip_features_sha256": sha256(chip_feature_path),
            "chip_feature_metadata": relative(chip_metadata_path),
            "chip_feature_metadata_sha256": sha256(chip_metadata_path),
            "split_table": relative(split_table_path),
            "split_table_sha256": sha256(split_table_path),
            "split_config": relative(split_config_path),
            "split_config_sha256": sha256(split_config_path),
        },
        "aggregation": {
            "unit": "tract_geoid",
            "input_feature": "frozen DINOv3 pooler_output",
            "input_dimension": chip_dim,
            "statistics": ["population_mean", "population_standard_deviation"],
            "standard_deviation_ddof": 0,
            "column_layout": {
                "mean": [0, chip_dim - 1],
                "standard_deviation": [chip_dim, chip_dim * 2 - 1],
            },
            "uses_all_chips": True,
        },
        "row_order": "tracts.csv feature_row; ascending tract_geoid",
        "outputs": {
            "features": relative(output_feature_path),
            "features_sha256": sha256(output_feature_path),
            "tracts": relative(output_table_path),
            "tracts_sha256": sha256(output_table_path),
            "train_normalization": relative(normalization_path),
            "train_normalization_sha256": sha256(normalization_path),
            "feature_shape": list(tract_features.shape),
            "feature_dtype": str(tract_features.dtype),
        },
        "counts": {
            "chips": manifest_rows,
            "tracts": len(table),
            "counties": int(table["county_geoid"].nunique()),
            "train_tracts": int(train_mask.sum()),
            "validation_tracts": int(table["split"].eq("validation").sum()),
            "test_tracts": int(table["split"].eq("test").sum()),
        },
        "quality_checks": {
            "all_features_finite": True,
            "negative_standard_deviations": 0,
            "near_constant_train_dimensions_replaced_by_unit_scale": int(
                near_constant.sum()
            ),
            "chips_per_tract": summary(chip_counts),
            "mean_vector_l2_norm": summary(mean_norms),
            "std_vector_l2_norm": summary(std_norms),
        },
        "train_only_normalization": {
            "fit_split": "train",
            "fit_tracts": int(train_mask.sum()),
            "feature_ddof": 0,
            "target": "poverty_rate",
            "target_mean": float(target_mean[0]),
            "target_scale": float(target_scale[0]),
            "application_rule": "(value - mean) / scale for every split",
        },
        "protocol_notes": [
            "The saved features.npy contains unnormalized raw tract features.",
            "Validation and test were excluded from all fitted normalization parameters.",
            "No model was fitted and no test prediction was produced in this step.",
        ],
    }
    output_metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
