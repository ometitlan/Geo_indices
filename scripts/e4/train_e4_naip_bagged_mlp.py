"""Train a small E4 MLP from stochastic chip bags without touching test."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/e4/e4_naip_bagged_mlp_v1.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--check-only", action="store_true")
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero no está disponible.")
    return torch.device(requested)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
    }


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else None


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return result


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    residuals = predictions - targets
    denominator = float(np.sum((targets - targets.mean()) ** 2))
    return {
        "n": int(len(targets)),
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "bias": float(np.mean(residuals)),
        "r2": None
        if denominator == 0
        else 1.0 - float(np.sum(residuals**2)) / denominator,
        "pearson": correlation(targets, predictions),
        "spearman": correlation(ranks(targets), ranks(predictions)),
    }


class SmallMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def build_epoch_views(
    chip_features: np.ndarray,
    tract_indices: list[np.ndarray],
    targets: np.ndarray,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    seed: int,
    epoch: int,
    views_per_tract: int,
    maximum_chips: int,
) -> tuple[np.ndarray, np.ndarray]:
    feature_dim = int(chip_features.shape[1])
    output_rows = len(tract_indices) * views_per_tract
    views = np.empty((output_rows, feature_dim * 2), dtype=np.float32)
    repeated_targets = np.repeat(targets.astype(np.float32), views_per_tract)
    output_row = 0
    for tract_position, available in enumerate(tract_indices):
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, epoch, tract_position])
        )
        sample_size = min(maximum_chips, int(available.size))
        for _ in range(views_per_tract):
            if sample_size == available.size:
                selected = available
            else:
                selected = rng.choice(available, size=sample_size, replace=False)
            values = np.asarray(chip_features[selected], dtype=np.float32)
            views[output_row, :feature_dim] = values.mean(axis=0, dtype=np.float64)
            views[output_row, feature_dim:] = values.std(
                axis=0, ddof=0, dtype=np.float64
            )
            output_row += 1
    views = ((views - feature_mean) / feature_scale).astype(np.float32)
    return views, repeated_targets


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
    data = config["data"]
    sampling = config["sampling"]
    training = config["training"]

    manifest_path = resolve(data["chip_manifest"])
    chip_feature_dir = resolve(data["chip_feature_dir"])
    chip_feature_path = chip_feature_dir / "features.npy"
    chip_metadata_path = chip_feature_dir / "metadata.json"
    tract_feature_dir = resolve(data["tract_feature_dir"])
    tract_feature_path = tract_feature_dir / "features.npy"
    tract_table_path = tract_feature_dir / "tracts.csv"
    normalization_path = tract_feature_dir / "train_normalization.npz"
    tract_metadata_path = tract_feature_dir / "metadata.json"
    split_config_path = resolve(data["split_config"])
    reference_path = resolve(data["reference_run_summary"])
    required_paths = (
        manifest_path,
        chip_feature_path,
        chip_metadata_path,
        tract_feature_path,
        tract_table_path,
        normalization_path,
        tract_metadata_path,
        split_config_path,
        reference_path,
    )
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    chip_metadata = json.loads(chip_metadata_path.read_text(encoding="utf-8"))
    tract_metadata = json.loads(tract_metadata_path.read_text(encoding="utf-8"))
    manifest_hash = sha256(manifest_path)
    if chip_metadata["e4_manifest_sha256"] != manifest_hash:
        raise ValueError("El manifiesto no corresponde al cache DINOv3.")
    if tract_metadata["sources"]["chip_manifest_sha256"] != manifest_hash:
        raise ValueError("Las features agregadas usan otro manifiesto.")
    if tract_metadata["sources"]["split_config_sha256"] != sha256(split_config_path):
        raise ValueError("La configuración del split cambió.")
    if tract_metadata["outputs"]["features_sha256"] != sha256(tract_feature_path):
        raise ValueError("Las features agregadas cambiaron.")
    if tract_metadata["outputs"]["train_normalization_sha256"] != sha256(
        normalization_path
    ):
        raise ValueError("El normalizador cambió.")

    chip_features = np.load(chip_feature_path, mmap_mode="r", allow_pickle=False)
    tract_features = np.load(tract_feature_path, allow_pickle=False).astype(
        np.float32, copy=False
    )
    table = pd.read_csv(
        tract_table_path, dtype={"tract_geoid": str, "county_geoid": str}
    )
    table["tract_geoid"] = table["tract_geoid"].str.zfill(11)
    normalization = np.load(normalization_path, allow_pickle=False)
    feature_mean = normalization["feature_mean"].astype(np.float32)
    feature_scale = normalization["feature_scale"].astype(np.float32)
    target_mean = float(normalization["target_mean"][0])
    target_scale = float(normalization["target_scale"][0])
    if tract_features.shape != (len(table), int(config["model"]["input_dim"])):
        raise ValueError("Forma inesperada de las features agregadas.")
    if not np.array_equal(table["feature_row"].to_numpy(), np.arange(len(table))):
        raise ValueError("tracts.csv no está alineado con features.npy.")

    by_tract: dict[str, list[int]] = defaultdict(list)
    manifest_rows = 0
    with manifest_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            by_tract[str(row["tract_geoid"]).zfill(11)].append(manifest_rows)
            manifest_rows += 1
    if manifest_rows != chip_features.shape[0]:
        raise ValueError("Número distinto de chips y embeddings.")
    if set(by_tract) != set(table["tract_geoid"]):
        raise ValueError("Tractos distintos entre manifiesto y tabla.")

    train_table = table.loc[table["split"] == "train"].reset_index(drop=True)
    validation_table = table.loc[table["split"] == "validation"].reset_index(drop=True)
    if len(train_table) != 555 or len(validation_table) != 70:
        raise ValueError("Conteos inesperados del split.")
    train_indices = [
        np.asarray(by_tract[geoid], dtype=np.int64) for geoid in train_table["tract_geoid"]
    ]
    train_targets = train_table[data["target"]].to_numpy(dtype=np.float32)
    validation_rows = validation_table["feature_row"].to_numpy(dtype=np.int64)
    validation_features = (
        (tract_features[validation_rows] - feature_mean) / feature_scale
    ).astype(np.float32)
    validation_targets = validation_table[data["target"]].to_numpy(dtype=np.float32)
    if not np.isfinite(validation_features).all():
        raise ValueError("Features de validación no finitas.")

    device = choose_device(str(training["device"]))
    check_views, check_targets = build_epoch_views(
        chip_features=chip_features,
        tract_indices=train_indices,
        targets=train_targets,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        seed=int(training["seeds"][0]),
        epoch=1,
        views_per_tract=int(sampling["views_per_tract_per_epoch"]),
        maximum_chips=int(sampling["maximum_chips_per_view"]),
    )
    expected_views = len(train_table) * int(sampling["views_per_tract_per_epoch"])
    if check_views.shape != (expected_views, tract_features.shape[1]):
        raise ValueError("Forma inesperada de las vistas de entrenamiento.")
    if len(check_targets) != expected_views or not np.isfinite(check_views).all():
        raise ValueError("Vistas de entrenamiento inválidas.")
    check_model = SmallMLP(
        input_dim=int(config["model"]["input_dim"]),
        hidden_dim=int(config["model"]["hidden_dim"]),
        dropout=float(config["model"]["dropout"]),
    ).to(device)
    with torch.inference_mode():
        check_output = check_model(torch.from_numpy(check_views[:8]).to(device))
    if check_output.shape != (8,) or not torch.isfinite(check_output).all():
        raise RuntimeError("Forward inválido.")

    chips_per_tract = np.asarray([len(indices) for indices in train_indices])
    check = {
        "status": "ok",
        "device": str(device),
        "train_tracts": len(train_table),
        "validation_tracts": len(validation_table),
        "views_per_epoch": expected_views,
        "view_shape": list(check_views.shape),
        "chips_per_view_maximum": int(sampling["maximum_chips_per_view"]),
        "train_tracts_with_stochastic_subsets": int(
            np.sum(chips_per_tract > int(sampling["maximum_chips_per_view"]))
        ),
        "train_tracts_using_all_chips": int(
            np.sum(chips_per_tract <= int(sampling["maximum_chips_per_view"]))
        ),
        "parameters": int(sum(value.numel() for value in check_model.parameters())),
        "test_predictions": "disabled",
    }
    if args.check_only:
        print(json.dumps(check, indent=2, ensure_ascii=False))
        return

    run_dir = resolve(config["output"]["runs_dir"]) / config["output"][
        "experiment_name"
    ]
    if run_dir.exists():
        raise FileExistsError(f"La corrida ya existe: {run_dir}")
    model_dir = run_dir / "models"
    prediction_dir = run_dir / "predictions"
    model_dir.mkdir(parents=True)
    prediction_dir.mkdir()
    run_metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": relative(config_path),
        "config_sha256": sha256(config_path),
        "integrity": check,
        "git": git_state(),
        "test_policy": "No test features are passed to the model and no test predictions are saved.",
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    validation_tensor = torch.from_numpy(validation_features).to(device)
    results: list[dict[str, Any]] = []
    for seed_value in training["seeds"]:
        seed = int(seed_value)
        set_seed(seed)
        model = SmallMLP(
            input_dim=int(config["model"]["input_dim"]),
            hidden_dim=int(config["model"]["hidden_dim"]),
            dropout=float(config["model"]["dropout"]),
        ).to(device)
        optimizer = AdamW(
            model.parameters(),
            lr=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(training["scheduler_factor"]),
            patience=int(training["scheduler_patience"]),
            min_lr=float(training["minimum_learning_rate"]),
        )
        best_mae = math.inf
        best_epoch = 0
        epochs_without_improvement = 0
        history: list[dict[str, float | int]] = []
        checkpoint_path = model_dir / f"bagged_mlp_seed{seed}.pt"
        maximum_epochs = int(training["maximum_epochs"])
        minimum_epochs = int(training["minimum_epochs_to_run"])
        patience = int(training["early_stopping_patience_after_minimum"])

        for epoch in range(1, maximum_epochs + 1):
            epoch_views, epoch_targets = build_epoch_views(
                chip_features=chip_features,
                tract_indices=train_indices,
                targets=train_targets,
                feature_mean=feature_mean,
                feature_scale=feature_scale,
                seed=seed,
                epoch=epoch,
                views_per_tract=int(sampling["views_per_tract_per_epoch"]),
                maximum_chips=int(sampling["maximum_chips_per_view"]),
            )
            epoch_targets_z = ((epoch_targets - target_mean) / target_scale).astype(
                np.float32
            )
            generator = torch.Generator().manual_seed(seed * 1000 + epoch)
            loader = DataLoader(
                TensorDataset(
                    torch.from_numpy(epoch_views), torch.from_numpy(epoch_targets_z)
                ),
                batch_size=int(training["batch_size"]),
                shuffle=True,
                num_workers=0,
                pin_memory=device.type == "cuda",
                generator=generator,
            )
            model.train()
            train_loss = 0.0
            train_count = 0
            for batch_features, batch_targets in loader:
                batch_features = batch_features.to(device, non_blocking=True)
                batch_targets = batch_targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                prediction_z = model(batch_features)
                loss = F.smooth_l1_loss(
                    prediction_z,
                    batch_targets,
                    beta=float(training["huber_beta"]),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(training["gradient_clip"])
                )
                optimizer.step()
                count = int(batch_targets.shape[0])
                train_count += count
                train_loss += float(loss.item()) * count

            model.eval()
            with torch.inference_mode():
                validation_prediction = (
                    model(validation_tensor).cpu().numpy() * target_scale + target_mean
                )
            validation_mae = float(
                np.mean(np.abs(validation_prediction - validation_targets))
            )
            scheduler.step(validation_mae)
            history.append(
                {
                    "epoch": epoch,
                    "train_huber": train_loss / train_count,
                    "validation_mae": validation_mae,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                }
            )
            if validation_mae < best_mae:
                best_mae = validation_mae
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state": {
                            key: value.detach().cpu()
                            for key, value in model.state_dict().items()
                        },
                        "seed": seed,
                        "best_epoch": epoch,
                        "validation_mae": validation_mae,
                        "target_mean": target_mean,
                        "target_scale": target_scale,
                    },
                    checkpoint_path,
                )
            else:
                epochs_without_improvement += 1
            if epoch >= minimum_epochs and epochs_without_improvement >= patience:
                break

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        with torch.inference_mode():
            validation_prediction = (
                model(validation_tensor).cpu().numpy() * target_scale + target_mean
            ).astype(np.float32)
        result = {
            "seed": seed,
            "best_epoch": int(checkpoint["best_epoch"]),
            "epochs_completed": len(history),
            "checkpoint": relative(checkpoint_path),
            **regression_metrics(validation_targets, validation_prediction),
        }
        results.append(result)
        (model_dir / f"bagged_mlp_seed{seed}_history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        pd.DataFrame(
            {
                "tract_geoid": validation_table["tract_geoid"],
                "county_geoid": validation_table["county_geoid"],
                "target": validation_targets,
                "prediction": validation_prediction,
                "residual": validation_prediction - validation_targets,
            }
        ).to_csv(prediction_dir / f"bagged_mlp_seed{seed}_validation.csv", index=False)
        print(
            f"[validation] bagged_mlp seed={seed} epoch={result['best_epoch']} "
            f"mae={result['mae']:.6f} pearson={result['pearson']:.6f}"
        )

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    summary = {
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": "dinov3_mean_std_bagged_mlp_768_32_1",
        "validation_only": True,
        "test_predictions_generated": False,
        "sampling": sampling,
        "validation_summary": summarize(results),
        "validation_runs": results,
        "reference_v1_validation": {
            "constant_train_mean": reference["constant_train_mean"]["validation"],
            "dinov3_mean_std_linear": reference["validation_summary"][
                "dinov3_mean_std_linear"
            ],
            "dinov3_mean_std_mlp_768_128_1_post_epoch100": reference[
                "validation_summary"
            ]["dinov3_mean_std_mlp"],
        },
        "interpretation_rule": (
            "This is a validation-only development experiment. The existing test "
            "split must not be used to tune this model."
        ),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[output] {relative(summary_path)}")
    print(json.dumps(summary["validation_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
