"""Evaluate frozen bagged-MLP checkpoints on test for exploratory analysis.

This script never trains, selects checkpoints, or changes hyperparameters. It
records that the previously protected test split is now exploratory and should
not be used as a fresh holdout in later model decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.e4.train_e4_naip_bagged_mlp import (  # noqa: E402
    SmallMLP,
    choose_device,
    regression_metrics,
)


DEFAULT_CONFIG = PROJECT_ROOT / "configs/e4/e4_naip_bagged_mlp_v1.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return (PROJECT_ROOT / value).resolve() if not value.is_absolute() else value.resolve()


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


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    output: dict[str, dict[str, float | None]] = {}
    for name in ("mae", "rmse", "bias", "r2", "pearson", "spearman"):
        values = np.asarray(
            [row[name] for row in rows if row.get(name) is not None], dtype=np.float64
        )
        output[name] = {
            "mean": None if values.size == 0 else float(values.mean()),
            "std": None if values.size == 0 else float(values.std(ddof=0)),
        }
    return output


def main() -> None:
    args = parse_args()
    config_path = resolve(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    tract_feature_dir = resolve(config["data"]["tract_feature_dir"])
    feature_path = tract_feature_dir / "features.npy"
    table_path = tract_feature_dir / "tracts.csv"
    normalization_path = tract_feature_dir / "train_normalization.npz"
    metadata_path = tract_feature_dir / "metadata.json"
    reference_path = resolve(config["data"]["reference_run_summary"])
    run_dir = resolve(config["output"]["runs_dir"]) / config["output"][
        "experiment_name"
    ]
    model_dir = run_dir / "models"
    prediction_dir = run_dir / "predictions"
    training_summary_path = run_dir / "summary.json"
    output_path = run_dir / "test_exploratory_summary.json"

    for path in (
        feature_path,
        table_path,
        normalization_path,
        metadata_path,
        reference_path,
        training_summary_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"La evaluación ya existe: {output_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["outputs"]["features_sha256"] != sha256(feature_path):
        raise ValueError("features.npy no coincide con metadata.")
    if metadata["outputs"]["tracts_sha256"] != sha256(table_path):
        raise ValueError("tracts.csv no coincide con metadata.")
    if metadata["outputs"]["train_normalization_sha256"] != sha256(
        normalization_path
    ):
        raise ValueError("El normalizador no coincide con metadata.")

    training_summary = json.loads(training_summary_path.read_text(encoding="utf-8"))
    if training_summary.get("status") != "complete":
        raise ValueError("La corrida de validación no está completa.")
    expected_seeds = [int(value) for value in config["training"]["seeds"]]
    completed_seeds = sorted(int(row["seed"]) for row in training_summary["validation_runs"])
    if sorted(expected_seeds) != completed_seeds:
        raise ValueError("Los checkpoints completos no coinciden con las semillas configuradas.")

    features = np.load(feature_path, allow_pickle=False).astype(np.float32, copy=False)
    table = pd.read_csv(table_path, dtype={"tract_geoid": str, "county_geoid": str})
    table["tract_geoid"] = table["tract_geoid"].str.zfill(11)
    table["county_geoid"] = table["county_geoid"].str.zfill(5)
    if len(features) != len(table) or not np.array_equal(
        table["feature_row"].to_numpy(), np.arange(len(table))
    ):
        raise ValueError("Features y tabla de tractos no están alineadas.")
    normalization = np.load(normalization_path, allow_pickle=False)
    feature_mean = normalization["feature_mean"].astype(np.float32)
    feature_scale = normalization["feature_scale"].astype(np.float32)
    target_mean = float(normalization["target_mean"][0])
    target_scale = float(normalization["target_scale"][0])

    test_mask = table["split"].eq("test").to_numpy()
    test_table = table.loc[test_mask].reset_index(drop=True)
    if len(test_table) != 69:
        raise ValueError(f"Se esperaban 69 tractos de test, se encontraron {len(test_table)}.")
    test_features = ((features[test_mask] - feature_mean) / feature_scale).astype(
        np.float32
    )
    test_targets = test_table[config["data"]["target"]].to_numpy(dtype=np.float32)
    if not np.isfinite(test_features).all():
        raise ValueError("Features de test no finitas.")

    device = choose_device(str(config["training"]["device"]))
    test_tensor = torch.from_numpy(test_features).to(device)
    results: list[dict[str, Any]] = []
    prediction_matrix: list[np.ndarray] = []
    prediction_dir.mkdir(exist_ok=True)
    for seed in expected_seeds:
        checkpoint_path = model_dir / f"bagged_mlp_seed{seed}.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if int(checkpoint["seed"]) != seed:
            raise ValueError(f"Semilla incorrecta en {checkpoint_path}.")
        if abs(float(checkpoint["target_mean"]) - target_mean) > 1e-8 or abs(
            float(checkpoint["target_scale"]) - target_scale
        ) > 1e-8:
            raise ValueError("El checkpoint usa otro normalizador del objetivo.")
        model = SmallMLP(
            input_dim=int(config["model"]["input_dim"]),
            hidden_dim=int(config["model"]["hidden_dim"]),
            dropout=float(config["model"]["dropout"]),
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        with torch.inference_mode():
            predictions = (
                model(test_tensor).cpu().numpy() * target_scale + target_mean
            ).astype(np.float32)
        prediction_matrix.append(predictions)
        result = {
            "seed": seed,
            "checkpoint_best_epoch_from_validation": int(checkpoint["best_epoch"]),
            **regression_metrics(test_targets, predictions),
        }
        results.append(result)
        pd.DataFrame(
            {
                "tract_geoid": test_table["tract_geoid"],
                "county_geoid": test_table["county_geoid"],
                "target": test_targets,
                "prediction": predictions,
                "residual": predictions - test_targets,
            }
        ).to_csv(prediction_dir / f"bagged_mlp_seed{seed}_test_exploratory.csv", index=False)

    ensemble_prediction = np.mean(np.stack(prediction_matrix, axis=0), axis=0).astype(
        np.float32
    )
    ensemble_metrics = regression_metrics(test_targets, ensemble_prediction)
    pd.DataFrame(
        {
            "tract_geoid": test_table["tract_geoid"],
            "county_geoid": test_table["county_geoid"],
            "target": test_targets,
            "prediction": ensemble_prediction,
            "residual": ensemble_prediction - test_targets,
        }
    ).to_csv(prediction_dir / "bagged_mlp_ensemble_test_exploratory.csv", index=False)

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    summary = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": "exploratory test evaluation requested after training",
        "training_or_checkpoint_selection_performed": False,
        "test_tracts": len(test_table),
        "checkpoint_selection_source": "validation only",
        "per_seed_summary": summarize(results),
        "per_seed_results": results,
        "five_seed_mean_prediction_ensemble": {
            "predeclared_during_training": False,
            "purpose": "descriptive stability summary; not a selection criterion",
            **ensemble_metrics,
        },
        "reference_v1_test": {
            "constant_train_mean": reference["constant_train_mean"]["test"],
            "dinov3_mean_linear": reference["test_summary"]["dinov3_mean_linear"],
            "dinov3_mean_std_linear": reference["test_summary"][
                "dinov3_mean_std_linear"
            ],
            "dinov3_mean_std_mlp_768_128_1_post_epoch100": reference["test_summary"][
                "dinov3_mean_std_mlp"
            ],
        },
        "protocol_consequence": (
            "This test split is now exploratory and is not an untouched holdout "
            "for subsequent model development."
        ),
    }
    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[output] {relative(output_path)}")
    print(
        json.dumps(
            {
                "per_seed_summary": summary["per_seed_summary"],
                "ensemble": summary["five_seed_mean_prediction_ensemble"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
