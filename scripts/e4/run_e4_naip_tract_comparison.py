"""Run the fixed E4 tract-level baseline comparison.

Training and architecture selection use train/validation only. The test split
is loaded up front for integrity checks, but predictions are not computed until
all learned candidates have finished and one architecture has been selected
from mean validation MAE across seeds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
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
DEFAULT_CONFIG = PROJECT_ROOT / "configs/e4/e4_naip_tract_comparison_v1.json"
SPLITS = ("train", "validation", "test")
LEARNED_MODELS = (
    "dinov3_mean_linear",
    "dinov3_mean_std_linear",
    "dinov3_mean_std_mlp",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Valida datos, normalización y forward passes sin crear una corrida.",
    )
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


def choose_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero no está disponible.")
    return torch.device(value)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
    }


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else None


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    residuals = predictions - targets
    denominator = float(np.sum((targets - targets.mean()) ** 2))
    r2 = None if denominator == 0 else 1.0 - float(np.sum(residuals**2)) / denominator
    return {
        "n": int(len(targets)),
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "bias": float(np.mean(residuals)),
        "r2": r2,
        "pearson": safe_correlation(targets, predictions),
        "spearman": safe_correlation(average_ranks(targets), average_ranks(predictions)),
    }


def summarize_runs(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    result: dict[str, dict[str, float | None]] = {}
    for metric in ("mae", "rmse", "bias", "r2", "pearson", "spearman"):
        values = np.asarray(
            [row[metric] for row in rows if row.get(metric) is not None],
            dtype=np.float64,
        )
        result[metric] = {
            "mean": None if values.size == 0 else float(values.mean()),
            "std": None if values.size == 0 else float(values.std(ddof=0)),
        }
    return result


class Regressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        model_type: str,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if model_type == "linear":
            self.network = nn.Linear(input_dim, 1)
        elif model_type == "mlp":
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        else:
            raise ValueError(f"Tipo de modelo desconocido: {model_type}")

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def model_input_dim(model_config: dict[str, Any], mean_dim: int) -> int:
    return mean_dim if model_config["input"] == "mean" else mean_dim * 2


def train_one(
    model_name: str,
    model_config: dict[str, Any],
    seed: int,
    config: dict[str, Any],
    split_arrays: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]],
    mean_dim: int,
    target_mean: float,
    target_scale: float,
    device: torch.device,
    model_dir: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    training = config["training"]
    set_seed(seed)
    input_dim = model_input_dim(model_config, mean_dim)
    model = Regressor(
        input_dim=input_dim,
        model_type=model_config["type"],
        hidden_dim=int(model_config.get("hidden_dim", 128)),
        dropout=float(model_config.get("dropout", 0.0)),
    ).to(device)

    train_x, train_y, _ = split_arrays["train"]
    validation_x, validation_y, _ = split_arrays["validation"]
    train_x_tensor = torch.from_numpy(train_x[:, :input_dim])
    train_y_tensor = torch.from_numpy(
        ((train_y - target_mean) / target_scale).astype(np.float32)
    )
    validation_x_tensor = torch.from_numpy(validation_x[:, :input_dim]).to(device)
    train_dataset = TensorDataset(train_x_tensor, train_y_tensor)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        num_workers=0,
        generator=generator,
        pin_memory=device.type == "cuda",
    )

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
    maximum_epochs = int(training["epochs"])
    minimum_epochs = int(training["minimum_epochs_before_selection"])
    patience = int(training["early_stopping_patience"])
    minimum_delta = float(training["early_stopping_min_delta"])
    best_mae = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    checkpoint_path = model_dir / f"{model_name}_seed{seed}.pt"

    for epoch in range(1, maximum_epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_count = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction_z = model(batch_x)
            loss = F.smooth_l1_loss(
                prediction_z,
                batch_y,
                beta=float(training["huber_beta"]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["gradient_clip"])
            )
            optimizer.step()
            count = int(batch_x.shape[0])
            epoch_loss += float(loss.item()) * count
            epoch_count += count

        model.eval()
        with torch.inference_mode():
            validation_prediction = (
                model(validation_x_tensor).cpu().numpy() * target_scale + target_mean
            )
        validation_mae = float(np.mean(np.abs(validation_prediction - validation_y)))
        scheduler.step(validation_mae)
        history.append(
            {
                "epoch": epoch,
                "train_huber": epoch_loss / epoch_count,
                "validation_mae": validation_mae,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if epoch >= minimum_epochs:
            previous_best = best_mae
            if validation_mae < best_mae:
                best_mae = validation_mae
                best_epoch = epoch
                torch.save(
                    {
                        "model_state": {
                            key: value.detach().cpu()
                            for key, value in model.state_dict().items()
                        },
                        "model_name": model_name,
                        "model_config": model_config,
                        "input_dim": input_dim,
                        "seed": seed,
                        "best_epoch": epoch,
                        "validation_mae": validation_mae,
                        "target_mean": target_mean,
                        "target_scale": target_scale,
                    },
                    checkpoint_path,
                )
            if validation_mae < previous_best - minimum_delta:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_epoch == 0 or not checkpoint_path.is_file():
        raise RuntimeError(f"No se guardó checkpoint para {model_name}, seed={seed}.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with torch.inference_mode():
        validation_prediction = (
            model(validation_x_tensor).cpu().numpy() * target_scale + target_mean
        ).astype(np.float32)
    validation_metrics = metrics(validation_y, validation_prediction)
    history_path = model_dir / f"{model_name}_seed{seed}_history.json"
    history_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    result = {
        "model": model_name,
        "seed": seed,
        "input_dim": input_dim,
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "checkpoint": relative(checkpoint_path),
        "history": relative(history_path),
        **validation_metrics,
    }
    return result, validation_prediction


def load_model_prediction(
    checkpoint_path: Path,
    model_config: dict[str, Any],
    features: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = Regressor(
        input_dim=int(checkpoint["input_dim"]),
        model_type=model_config["type"],
        hidden_dim=int(model_config.get("hidden_dim", 128)),
        dropout=float(model_config.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tensor = torch.from_numpy(features[:, : int(checkpoint["input_dim"])]).to(device)
    with torch.inference_mode():
        prediction = (
            model(tensor).cpu().numpy() * float(checkpoint["target_scale"])
            + float(checkpoint["target_mean"])
        )
    return prediction.astype(np.float32)


def save_predictions(
    path: Path,
    table: pd.DataFrame,
    targets: np.ndarray,
    predictions: np.ndarray,
    model: str,
    seed: int | None,
) -> None:
    frame = pd.DataFrame(
        {
            "tract_geoid": table["tract_geoid"].astype(str).str.zfill(11),
            "county_geoid": table["county_geoid"].astype(str).str.zfill(5),
            "split": table["split"],
            "model": model,
            "seed": "constant" if seed is None else seed,
            "target": targets,
            "prediction": predictions,
            "residual": predictions - targets,
        }
    )
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    args = parse_args()
    config_path = resolve(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    feature_dir = resolve(config["data"]["feature_dir"])
    feature_path = feature_dir / "features.npy"
    table_path = feature_dir / "tracts.csv"
    normalization_path = feature_dir / "train_normalization.npz"
    metadata_path = feature_dir / "metadata.json"
    split_config_path = resolve(config["data"]["split_config"])
    for path in (
        feature_path,
        table_path,
        normalization_path,
        metadata_path,
        split_config_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sha256(feature_path) != metadata["outputs"]["features_sha256"]:
        raise ValueError("El hash de features.npy no coincide con metadata.")
    if sha256(table_path) != metadata["outputs"]["tracts_sha256"]:
        raise ValueError("El hash de tracts.csv no coincide con metadata.")
    if sha256(normalization_path) != metadata["outputs"]["train_normalization_sha256"]:
        raise ValueError("El hash del normalizador no coincide con metadata.")
    if sha256(split_config_path) != metadata["sources"]["split_config_sha256"]:
        raise ValueError("La configuración del split cambió después de agregar features.")

    features = np.load(feature_path, allow_pickle=False).astype(np.float32, copy=False)
    table = pd.read_csv(
        table_path,
        dtype={"tract_geoid": str, "county_geoid": str},
    )
    normalization = np.load(normalization_path, allow_pickle=False)
    feature_mean = normalization["feature_mean"].astype(np.float32)
    feature_scale = normalization["feature_scale"].astype(np.float32)
    target_mean = float(normalization["target_mean"][0])
    target_scale = float(normalization["target_scale"][0])
    if tuple(features.shape) != tuple(metadata["outputs"]["feature_shape"]):
        raise ValueError("La forma de features.npy no coincide con metadata.")
    if len(table) != len(features) or not np.array_equal(
        table["feature_row"].to_numpy(), np.arange(len(table))
    ):
        raise ValueError("La tabla de tractos no está alineada con features.npy.")
    if feature_mean.shape != (features.shape[1],) or feature_scale.shape != (
        features.shape[1],
    ):
        raise ValueError("El normalizador no tiene 768 componentes.")
    if not np.isfinite(features).all() or not np.all(feature_scale > 0):
        raise ValueError("Features o escalas inválidas.")

    standardized_features = ((features - feature_mean) / feature_scale).astype(np.float32)
    split_arrays: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {}
    expected_counts = config["protocol"]["split_counts"]
    for split in SPLITS:
        mask = table["split"].eq(split).to_numpy()
        frame = table.loc[mask].reset_index(drop=True)
        values = standardized_features[mask]
        targets = frame[config["data"]["target"]].to_numpy(dtype=np.float32)
        if len(frame) != int(expected_counts[split]):
            raise ValueError(
                f"Conteo inesperado en {split}: {len(frame)} != {expected_counts[split]}"
            )
        split_arrays[split] = (values, targets, frame)

    train_standardized = split_arrays["train"][0]
    if float(np.max(np.abs(train_standardized.mean(axis=0)))) > 2e-5:
        raise ValueError("La normalización de features no está centrada con train.")
    if float(np.max(np.abs(train_standardized.std(axis=0) - 1.0))) > 2e-5:
        raise ValueError("La normalización de features no tiene escala unitaria en train.")
    train_target = split_arrays["train"][1]
    if abs(float(train_target.mean()) - target_mean) > 1e-6:
        raise ValueError("La media del objetivo no corresponde a train.")

    mean_dim = int(config["data"]["mean_feature_dimension"])
    if features.shape[1] != int(config["data"]["mean_std_feature_dimension"]):
        raise ValueError("Dimensión agregada distinta de la configuración.")
    device = choose_device(str(config["training"]["device"]))
    for model_name in LEARNED_MODELS:
        model_config = config["models"][model_name]
        input_dim = model_input_dim(model_config, mean_dim)
        candidate = Regressor(
            input_dim=input_dim,
            model_type=model_config["type"],
            hidden_dim=int(model_config.get("hidden_dim", 128)),
            dropout=float(model_config.get("dropout", 0.0)),
        ).to(device)
        with torch.inference_mode():
            output = candidate(
                torch.from_numpy(split_arrays["train"][0][:2, :input_dim]).to(device)
            )
        if output.shape != (2,) or not torch.isfinite(output).all():
            raise RuntimeError(f"Forward inválido para {model_name}.")

    if args.check_only:
        print(
            json.dumps(
                {
                    "check_only": "ok",
                    "device": str(device),
                    "feature_shape": list(features.shape),
                    "split_counts": {
                        split: len(split_arrays[split][1]) for split in SPLITS
                    },
                    "target_mean_train": target_mean,
                    "target_scale_train": target_scale,
                    "seeds": config["training"]["seeds"],
                    "minimum_epochs_before_selection": config["training"][
                        "minimum_epochs_before_selection"
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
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
        "feature_metadata": relative(metadata_path),
        "feature_metadata_sha256": sha256(metadata_path),
        "device": str(device),
        "git": git_state(),
        "test_access_policy": (
            "No test predictions before validation summaries and selected architecture."
        ),
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    validation_rows: list[dict[str, Any]] = []
    constant_validation = np.full_like(
        split_arrays["validation"][1], target_mean, dtype=np.float32
    )
    constant_validation_metrics = metrics(
        split_arrays["validation"][1], constant_validation
    )
    save_predictions(
        prediction_dir / "constant_train_mean_validation.csv",
        split_arrays["validation"][2],
        split_arrays["validation"][1],
        constant_validation,
        "constant_train_mean",
        None,
    )

    for model_name in LEARNED_MODELS:
        model_config = config["models"][model_name]
        for seed in config["training"]["seeds"]:
            result, prediction = train_one(
                model_name=model_name,
                model_config=model_config,
                seed=int(seed),
                config=config,
                split_arrays=split_arrays,
                mean_dim=mean_dim,
                target_mean=target_mean,
                target_scale=target_scale,
                device=device,
                model_dir=model_dir,
            )
            validation_rows.append(result)
            save_predictions(
                prediction_dir / f"{model_name}_seed{seed}_validation.csv",
                split_arrays["validation"][2],
                split_arrays["validation"][1],
                prediction,
                model_name,
                int(seed),
            )
            print(
                f"[validation] {model_name} seed={seed} "
                f"epoch={result['best_epoch']} mae={result['mae']:.6f}"
            )

    validation_summary = {
        model_name: summarize_runs(
            [row for row in validation_rows if row["model"] == model_name]
        )
        for model_name in LEARNED_MODELS
    }
    selected_model = min(
        LEARNED_MODELS,
        key=lambda name: float(validation_summary[name]["mae"]["mean"]),
    )
    selection_record = {
        "selected_model": selected_model,
        "criterion": "lowest mean validation MAE across all configured seeds",
        "validation_mae_by_model": {
            name: validation_summary[name]["mae"] for name in LEARNED_MODELS
        },
        "selected_before_test_predictions": True,
        "selected_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "selection.json").write_text(
        json.dumps(selection_record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[selection] {selected_model}")

    # Final locked phase: test predictions are first computed after selection.
    test_rows: list[dict[str, Any]] = []
    constant_test = np.full_like(split_arrays["test"][1], target_mean, dtype=np.float32)
    constant_test_metrics = metrics(split_arrays["test"][1], constant_test)
    save_predictions(
        prediction_dir / "constant_train_mean_test.csv",
        split_arrays["test"][2],
        split_arrays["test"][1],
        constant_test,
        "constant_train_mean",
        None,
    )
    for row in validation_rows:
        model_name = str(row["model"])
        seed = int(row["seed"])
        checkpoint_path = resolve(row["checkpoint"])
        prediction = load_model_prediction(
            checkpoint_path=checkpoint_path,
            model_config=config["models"][model_name],
            features=split_arrays["test"][0],
            device=device,
        )
        result = {
            "model": model_name,
            "seed": seed,
            "selected_architecture": model_name == selected_model,
            **metrics(split_arrays["test"][1], prediction),
        }
        test_rows.append(result)
        save_predictions(
            prediction_dir / f"{model_name}_seed{seed}_test.csv",
            split_arrays["test"][2],
            split_arrays["test"][1],
            prediction,
            model_name,
            seed,
        )

    test_summary = {
        model_name: summarize_runs(
            [row for row in test_rows if row["model"] == model_name]
        )
        for model_name in LEARNED_MODELS
    }
    summary = {
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "selection": selection_record,
        "constant_train_mean": {
            "value": target_mean,
            "validation": constant_validation_metrics,
            "test": constant_test_metrics,
        },
        "validation_summary": validation_summary,
        "test_summary": test_summary,
        "validation_runs": validation_rows,
        "test_runs": test_rows,
        "interpretation_rule": (
            "Architecture selection is based only on validation. Test metrics "
            "for all predeclared controls are descriptive and must not trigger tuning."
        ),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[output] {relative(summary_path)}")
    print(
        json.dumps(
            {
                "selected_model": selected_model,
                "constant_validation_mae": constant_validation_metrics["mae"],
                "constant_test_mae": constant_test_metrics["mae"],
                "validation_mae": {
                    name: validation_summary[name]["mae"] for name in LEARNED_MODELS
                },
                "test_mae": {
                    name: test_summary[name]["mae"] for name in LEARNED_MODELS
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
