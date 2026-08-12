"""Train an E2 proportion head from cached frozen DINOv3 features."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.e2_features import E2CachedFeatureDataset
from src.evaluation.e2_reports import (
    compute_proportion_metrics,
    create_split_figures,
    plot_training_history,
    save_metrics,
    write_experiment_summary,
)
from src.models.e2_feature_head import E2CachedFeatureProportionModel
from src.training.e2_losses import SmoothL1RMSEProportionLoss


DEFAULT_MANIFEST = "data/processed/e2/chips_e2_6class.jsonl"
DEFAULT_FEATURE_DIR = "data/processed/e2/features/e2_6class_dinov3_vitl14_enhanced"
DEFAULT_SPLIT_CONFIG = "configs/e2/e2_6class_reference_split.json"
DEFAULT_RUNS_DIR = "outputs/e2/runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena una cabeza de proporciones sobre features DINOv3 cacheados."
    )
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--feature-dir", default=DEFAULT_FEATURE_DIR)
    parser.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--residual-blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--head-type", choices=["mlp", "residual"], default="residual")
    parser.add_argument("--smooth-l1-weight", type=float, default=0.7)
    parser.add_argument("--rmse-weight", type=float, default=0.3)
    parser.add_argument("--smooth-l1-beta", type=float, default=0.05)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--scheduler-patience", type=int, default=5)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--balanced-sampler",
        action="store_true",
        help="Muestrea segun la clase dominante del target para reducir desbalance.",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Omite la evaluacion final del holdout exploratorio.",
    )
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicito CUDA pero torch.cuda.is_available() es False")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_run_directories(run_dir: Path) -> Dict[str, Path]:
    if run_dir.exists():
        raise FileExistsError(
            f"El experimento ya existe: {run_dir}. Use otro --experiment-name."
        )
    directories = {
        "run": run_dir,
        "checkpoints": run_dir / "checkpoints",
        "metrics": run_dir / "metrics",
        "predictions": run_dir / "predictions",
        "figures": run_dir / "figures",
        "source_snapshot": run_dir / "source_snapshot",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=False)
    return directories


def configure_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("e2_feature_training")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def capture_git_state() -> Dict:
    def run_git(*arguments: str) -> Optional[str]:
        result = subprocess.run(
            ["git", *arguments],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    status = run_git("status", "--porcelain")
    return {
        "commit": run_git("rev-parse", "HEAD"),
        "branch": run_git("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
    }


def snapshot_training_source(destination: Path) -> None:
    relative_paths = [
        Path("scripts/e2/train_e2_feature_head.py"),
        Path("src/data/e2_features.py"),
        Path("src/models/e2_feature_head.py"),
        Path("src/models/e1_vit.py"),
        Path("src/training/e2_losses.py"),
        Path("src/evaluation/e2_reports.py"),
    ]
    for relative_path in relative_paths:
        source = PROJECT_ROOT / relative_path
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def create_train_sampler(
    dataset: E2CachedFeatureDataset,
    train_indices: Sequence[int],
    seed: int,
) -> WeightedRandomSampler:
    dominant = np.argmax(dataset.targets[np.asarray(train_indices)], axis=1)
    counts = np.bincount(dominant, minlength=dataset.num_classes)
    class_weights = np.zeros(dataset.num_classes, dtype=np.float64)
    nonzero = counts > 0
    class_weights[nonzero] = 1.0 / counts[nonzero]
    sample_weights = class_weights[dominant]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_indices),
        replacement=True,
        generator=generator,
    )


def create_loaders(
    dataset: E2CachedFeatureDataset,
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
    test_indices: Sequence[int],
    batch_size: int,
    num_workers: int,
    balanced_sampler: bool,
    seed: int,
    pin_memory: bool,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    train_subset = Subset(dataset, train_indices)
    generator = torch.Generator()
    generator.manual_seed(seed)
    if balanced_sampler:
        train_loader = DataLoader(
            train_subset,
            sampler=create_train_sampler(dataset, train_indices, seed),
            **common,
        )
    else:
        train_loader = DataLoader(
            train_subset,
            shuffle=True,
            generator=generator,
            **common,
        )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        shuffle=False,
        **common,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices),
        shuffle=False,
        **common,
    )
    return train_loader, validation_loader, test_loader


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_function: SmoothL1RMSEProportionLoss,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    gradient_clip: float = 0.0,
    collect_predictions: bool = False,
) -> Dict:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "smooth_l1": 0.0, "rmse": 0.0, "mae": 0.0}
    sample_count = 0
    prediction_batches: List[np.ndarray] = []
    target_batches: List[np.ndarray] = []
    index_batches: List[np.ndarray] = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for features, targets, indices in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            predictions = model(features)["probs"]
            components = loss_function.component_tensors(predictions, targets)
            loss = (
                loss_function.smooth_l1_weight * components["smooth_l1"]
                + loss_function.rmse_weight * components["rmse"]
            )

            if training:
                loss.backward()
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()

            batch_size = features.shape[0]
            sample_count += batch_size
            totals["loss"] += float(loss.item()) * batch_size
            for name in ("smooth_l1", "rmse", "mae"):
                totals[name] += float(components[name].item()) * batch_size

            if collect_predictions:
                prediction_batches.append(predictions.detach().cpu().numpy())
                target_batches.append(targets.detach().cpu().numpy())
                index_batches.append(indices.detach().cpu().numpy())

    result = {name: value / sample_count for name, value in totals.items()}
    result["n"] = sample_count
    if collect_predictions:
        result["predictions"] = np.concatenate(prediction_batches, axis=0)
        result["targets"] = np.concatenate(target_batches, axis=0)
        result["indices"] = np.concatenate(index_batches, axis=0)
    return result


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    epoch: int,
    best_epoch: int,
    best_validation_mae: float,
    model_config: Dict,
    class_names: Sequence[str],
    feature_metadata: Dict,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation_mae": best_validation_mae,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "model_config": model_config,
            "class_names": list(class_names),
            "feature_metadata": feature_metadata,
        },
        path,
    )


def save_predictions(
    path: Path,
    result: Dict,
    dataset: E2CachedFeatureDataset,
) -> None:
    indices = result["indices"].astype(np.int64)
    records = [dataset.records[int(index)] for index in indices]
    np.savez_compressed(
        path,
        indices=indices,
        sample_ids=np.asarray([record["sample_id"] for record in records]),
        regions=np.asarray([record["region"] for record in records]),
        targets=result["targets"].astype(np.float32),
        predictions=result["predictions"].astype(np.float32),
        class_names=np.asarray(dataset.class_names),
    )


def evaluate_and_export(
    split_name: str,
    loader: DataLoader,
    model: torch.nn.Module,
    loss_function: SmoothL1RMSEProportionLoss,
    device: torch.device,
    dataset: E2CachedFeatureDataset,
    directories: Dict[str, Path],
) -> Tuple[Dict, Dict]:
    result = run_epoch(
        model=model,
        loader=loader,
        loss_function=loss_function,
        device=device,
        collect_predictions=True,
    )
    records = [dataset.records[int(index)] for index in result["indices"]]
    regions = [record["region"] for record in records]
    metrics = compute_proportion_metrics(
        targets=result["targets"],
        predictions=result["predictions"],
        class_names=dataset.class_names,
        regions=regions,
    )
    metrics["loss"] = {
        "combined": result["loss"],
        "smooth_l1": result["smooth_l1"],
        "rmse_batch_average": result["rmse"],
        "mae_batch_average": result["mae"],
    }
    slug = split_name.lower().replace(" ", "_")
    save_metrics(metrics, directories["metrics"] / f"{slug}.json")
    save_predictions(directories["predictions"] / f"{slug}.npz", result, dataset)
    create_split_figures(
        targets=result["targets"],
        predictions=result["predictions"],
        class_names=dataset.class_names,
        metrics=metrics,
        split_name=split_name,
        figures_dir=directories["figures"],
    )
    return metrics, result


def save_artifact_index(run_dir: Path) -> None:
    artifacts = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "artifacts.json":
            artifacts.append(
                {
                    "path": path.relative_to(run_dir).as_posix(),
                    "bytes": path.stat().st_size,
                }
            )
    (run_dir / "artifacts.json").write_text(
        json.dumps(artifacts, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    manifest_path = resolve_path(args.manifest)
    feature_dir = resolve_path(args.feature_dir)
    split_config_path = resolve_path(args.split_config)
    runs_dir = resolve_path(args.runs_dir)
    run_dir = runs_dir / args.experiment_name
    directories = prepare_run_directories(run_dir)
    logger = configure_logger(run_dir / "training.log")
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()

    try:
        split_config = json.loads(split_config_path.read_text(encoding="utf-8"))
        dataset = E2CachedFeatureDataset(manifest_path, feature_dir)
        train_indices, validation_indices, test_indices = dataset.split_indices(
            split_config["validation_regions"],
            split_config["test_regions"],
        )
        train_loader, validation_loader, test_loader = create_loaders(
            dataset=dataset,
            train_indices=train_indices,
            validation_indices=validation_indices,
            test_indices=test_indices,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            balanced_sampler=args.balanced_sampler,
            seed=args.seed,
            pin_memory=device.type == "cuda",
        )

        model_config = {
            "feature_dim": dataset.feature_dim,
            "num_classes": dataset.num_classes,
            "hidden_dim": args.hidden_dim,
            "residual_blocks": args.residual_blocks,
            "dropout": args.dropout,
            "head_type": args.head_type,
        }
        model = E2CachedFeatureProportionModel(**model_config).to(device)
        loss_function = SmoothL1RMSEProportionLoss(
            smooth_l1_weight=args.smooth_l1_weight,
            rmse_weight=args.rmse_weight,
            beta=args.smooth_l1_beta,
        )
        optimizer = AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
            min_lr=args.min_learning_rate,
        )
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )

        run_config = {
            "experiment_name": args.experiment_name,
            "started_utc": started_utc,
            "project_root": str(PROJECT_ROOT),
            "paths": {
                "manifest": str(manifest_path),
                "feature_dir": str(feature_dir),
                "split_config": str(split_config_path),
                "run_dir": str(run_dir),
            },
            "device": str(device),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy_version": np.__version__,
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "gpu": (
                    torch.cuda.get_device_name(device)
                    if device.type == "cuda"
                    else None
                ),
                "git": capture_git_state(),
            },
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "seed": args.seed,
            "training": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "gradient_clip": args.gradient_clip,
                "balanced_sampler": args.balanced_sampler,
                "num_workers": args.num_workers,
                "early_stopping_patience": args.early_stopping_patience,
                "early_stopping_min_delta": args.early_stopping_min_delta,
                "scheduler_patience": args.scheduler_patience,
                "scheduler_factor": args.scheduler_factor,
                "min_learning_rate": args.min_learning_rate,
            },
            "loss": {
                "name": "SmoothL1RMSEProportionLoss",
                "smooth_l1_weight": loss_function.smooth_l1_weight,
                "rmse_weight": loss_function.rmse_weight,
                "smooth_l1_beta": args.smooth_l1_beta,
            },
            "model": model_config,
            "trainable_parameters": trainable_parameters,
            "classes": dataset.class_names,
            "split": {
                **split_config,
                "counts": {
                    "train": len(train_indices),
                    "validation": len(validation_indices),
                    "test": len(test_indices),
                },
                "region_counts": {
                    "train": dataset.region_counts(train_indices),
                    "validation": dataset.region_counts(validation_indices),
                    "test": dataset.region_counts(test_indices),
                },
            },
            "feature_metadata": dataset.metadata,
            "evaluation": {
                "skip_test": args.skip_test,
                "selection_metric": "validation_mae",
            },
        }
        (run_dir / "config.json").write_text(
            json.dumps(run_config, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        shutil.copy2(split_config_path, run_dir / "split.json")
        shutil.copy2(dataset.metadata_path, run_dir / "feature_metadata.json")
        snapshot_training_source(directories["source_snapshot"])

        logger.info("Experimento: %s", args.experiment_name)
        logger.info("Dispositivo: %s", device)
        logger.info(
            "Muestras train=%d validation=%d test=%d",
            len(train_indices),
            len(validation_indices),
            len(test_indices),
        )
        logger.info(
            "Modelo: %s parametros entrenables=%s",
            model_config,
            f"{trainable_parameters:,}",
        )

        history: List[Dict] = []
        history_path = run_dir / "history.jsonl"
        best_validation_mae = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            train_result = run_epoch(
                model=model,
                loader=train_loader,
                loss_function=loss_function,
                device=device,
                optimizer=optimizer,
                gradient_clip=args.gradient_clip,
            )
            validation_result = run_epoch(
                model=model,
                loader=validation_loader,
                loss_function=loss_function,
                device=device,
            )
            validation_mae = validation_result["mae"]
            scheduler.step(validation_mae)
            learning_rate = optimizer.param_groups[0]["lr"]

            improved = (
                best_validation_mae - validation_mae
            ) > args.early_stopping_min_delta
            if improved:
                best_validation_mae = validation_mae
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(
                    directories["checkpoints"] / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_epoch,
                    best_validation_mae,
                    model_config,
                    dataset.class_names,
                    dataset.metadata,
                )
            else:
                epochs_without_improvement += 1

            epoch_row = {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "train_smooth_l1": train_result["smooth_l1"],
                "train_rmse": train_result["rmse"],
                "train_mae": train_result["mae"],
                "validation_loss": validation_result["loss"],
                "validation_smooth_l1": validation_result["smooth_l1"],
                "validation_rmse": validation_result["rmse"],
                "validation_mae": validation_mae,
                "learning_rate": learning_rate,
                "improved": improved,
                "seconds": time.perf_counter() - epoch_started,
            }
            history.append(epoch_row)
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(epoch_row, ensure_ascii=True) + "\n")

            save_checkpoint(
                directories["checkpoints"] / "last.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_epoch,
                best_validation_mae,
                model_config,
                dataset.class_names,
                dataset.metadata,
            )
            logger.info(
                "Epoca %03d | train loss %.5f MAE %.5f | val loss %.5f MAE %.5f "
                "| lr %.2e | mejor=%s | %.1fs",
                epoch,
                train_result["loss"],
                train_result["mae"],
                validation_result["loss"],
                validation_mae,
                learning_rate,
                improved,
                epoch_row["seconds"],
            )
            if epochs_without_improvement >= args.early_stopping_patience:
                logger.info(
                    "Early stopping: %d epocas sin mejora suficiente.",
                    epochs_without_improvement,
                )
                break

        plot_training_history(history, directories["figures"] / "training_history.png")
        best_checkpoint = torch.load(
            directories["checkpoints"] / "best.pt",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(best_checkpoint["model_state_dict"])
        logger.info(
            "Evaluando best.pt de epoca %d con validation MAE %.6f",
            best_checkpoint["epoch"],
            best_checkpoint["best_validation_mae"],
        )

        validation_metrics, _ = evaluate_and_export(
            split_name="validation",
            loader=validation_loader,
            model=model,
            loss_function=loss_function,
            device=device,
            dataset=dataset,
            directories=directories,
        )
        test_metrics = None
        if not args.skip_test:
            test_metrics, _ = evaluate_and_export(
                split_name="test",
                loader=test_loader,
                model=model,
                loss_function=loss_function,
                device=device,
                dataset=dataset,
                directories=directories,
            )

        elapsed_seconds = time.perf_counter() - started
        summary = {
            "experiment_name": args.experiment_name,
            "status": "completed",
            "best_epoch": int(best_checkpoint["epoch"]),
            "epochs_ran": len(history),
            "best_validation_mae_during_training": float(
                best_checkpoint["best_validation_mae"]
            ),
            "validation": validation_metrics["overall"],
            "test": test_metrics["overall"] if test_metrics is not None else None,
            "elapsed_seconds": elapsed_seconds,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_metrics(summary, directories["metrics"] / "summary.json")
        write_experiment_summary(
            path=run_dir / "summary.md",
            experiment_name=args.experiment_name,
            best_epoch=int(best_checkpoint["epoch"]),
            validation_metrics=validation_metrics,
            test_metrics=test_metrics,
            class_names=dataset.class_names,
            split_status=split_config.get("status", "unspecified"),
        )
        save_artifact_index(run_dir)
        logger.info(
            "Completado en %.1fs | validation MAE %.5f%s",
            elapsed_seconds,
            validation_metrics["overall"]["mae"],
            (
                f" | test MAE {test_metrics['overall']['mae']:.5f}"
                if test_metrics is not None
                else ""
            ),
        )
        logger.info("Artefactos: %s", run_dir)
    except Exception:
        logger.exception("El experimento fallo")
        raise


if __name__ == "__main__":
    main()
