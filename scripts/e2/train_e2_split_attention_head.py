"""Train split attention pooling over DINOv3 special and spatial tokens."""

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

from src.data.e2_features import E2CachedSplitTokenDataset
from src.evaluation.e2_reports import (
    compute_proportion_metrics,
    create_split_figures,
    plot_training_history,
    save_metrics,
    write_experiment_summary,
)
from src.models.e2_split_attention_head import E2SplitAttentionProportionModel
from src.training.e2_losses import (
    JensenShannonRMSEProportionLoss,
    JensenShannonSmoothL1BiasProportionLoss,
)


DEFAULT_MANIFEST = "data/processed/e2/chips_e2_6class.jsonl"
DEFAULT_SOURCE_MANIFEST = "data/processed/e2/chips_e2_6class.jsonl"
DEFAULT_TOKEN_DIR = "data/processed/e2/features/e2_6class_dinov3_vits14_tokens"
DEFAULT_SPECIAL_DIR = (
    "data/processed/e2/features/e2_6class_dinov3_vits14_special_tokens"
)
DEFAULT_SPLIT_CONFIG = "configs/e2/e2_6class_reference_split.json"
DEFAULT_RUNS_DIR = "outputs/e2/runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Entrena una cabeza que resume por atencion CLS/registers y tokens "
            "espaciales por separado, concatena ambos resumenes y predice una "
            "distribucion de clases por chip."
        )
    )
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--source-manifest",
        default=DEFAULT_SOURCE_MANIFEST,
        help=(
            "Manifest usado al extraer tokens. Permite entrenar otra taxonomia "
            "si las filas de imagen son identicas."
        ),
    )
    parser.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    parser.add_argument("--special-token-dir", default=DEFAULT_SPECIAL_DIR)
    parser.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--head-hidden-dim", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--loss-type",
        choices=["js_rmse", "js_smoothl1_bias"],
        default="js_rmse",
        help=(
            "js_rmse reproduce la perdida usada antes. "
            "js_smoothl1_bias suaviza etiquetas NLCD y reduce castigo de outliers."
        ),
    )
    parser.add_argument("--js-weight", type=float, default=0.7)
    parser.add_argument("--rmse-weight", type=float, default=0.3)
    parser.add_argument("--smooth-l1-weight", type=float, default=0.35)
    parser.add_argument("--class-bias-weight", type=float, default=0.10)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--smooth-l1-beta", type=float, default=0.05)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--scheduler-patience", type=int, default=8)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--eval-checkpoint",
        choices=["best", "last"],
        default="best",
        help=(
            "Checkpoint usado para exportar metricas y predicciones al final. "
            "'best' usa menor MAE de validacion; 'last' usa el ultimo epoch."
        ),
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="Solo para smoke tests. 0 usa todo train.",
    )
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=0,
        help="Solo para smoke tests. 0 usa todo validation/test.",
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
        raise RuntimeError("Se solicito CUDA pero no esta disponible")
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
    logger = logging.getLogger("e2_split_attention_training")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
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
        return result.stdout.strip() if result.returncode == 0 else None

    status = run_git("status", "--porcelain")
    return {
        "commit": run_git("rev-parse", "HEAD"),
        "branch": run_git("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
    }


def snapshot_training_source(destination: Path) -> None:
    relative_paths = [
        Path("scripts/e2/train_e2_split_attention_head.py"),
        Path("src/data/e2_features.py"),
        Path("src/models/e2_split_attention_head.py"),
        Path("src/training/e2_losses.py"),
        Path("src/evaluation/e2_reports.py"),
    ]
    for relative_path in relative_paths:
        source = PROJECT_ROOT / relative_path
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def create_train_sampler(
    dataset: E2CachedSplitTokenDataset,
    train_indices: Sequence[int],
    seed: int,
) -> WeightedRandomSampler:
    dominant = np.argmax(dataset.targets[np.asarray(train_indices)], axis=1)
    counts = np.bincount(dominant, minlength=dataset.num_classes)
    weights = np.zeros(dataset.num_classes, dtype=np.float64)
    weights[counts > 0] = 1.0 / counts[counts > 0]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        torch.as_tensor(weights[dominant], dtype=torch.double),
        num_samples=len(train_indices),
        replacement=True,
        generator=generator,
    )


def create_loaders(
    dataset: E2CachedSplitTokenDataset,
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
            generator=torch.Generator().manual_seed(seed),
            **common,
        )
    validation_loader = DataLoader(Subset(dataset, validation_indices), shuffle=False, **common)
    test_loader = DataLoader(Subset(dataset, test_indices), shuffle=False, **common)
    return train_loader, validation_loader, test_loader


def build_loss_function(args: argparse.Namespace) -> torch.nn.Module:
    if args.loss_type == "js_rmse":
        return JensenShannonRMSEProportionLoss(
            js_weight=args.js_weight,
            rmse_weight=args.rmse_weight,
        )
    if args.loss_type == "js_smoothl1_bias":
        return JensenShannonSmoothL1BiasProportionLoss(
            js_weight=args.js_weight,
            smooth_l1_weight=args.smooth_l1_weight,
            class_bias_weight=args.class_bias_weight,
            label_smoothing=args.label_smoothing,
            beta=args.smooth_l1_beta,
        )
    raise ValueError(f"loss_type no soportado: {args.loss_type}")


def loss_config(loss_function: torch.nn.Module) -> Dict:
    names = (
        "js_weight",
        "rmse_weight",
        "smooth_l1_weight",
        "class_bias_weight",
        "label_smoothing",
        "beta",
        "epsilon",
    )
    config = {"name": loss_function.__class__.__name__}
    for name in names:
        if hasattr(loss_function, name):
            config[name] = getattr(loss_function, name)
    return config


def attention_diagnostics(
    special_attention: np.ndarray,
    spatial_attention: np.ndarray,
    special_token_names: Sequence[str],
) -> Dict:
    epsilon = 1e-12
    special = np.asarray(special_attention, dtype=np.float64)
    spatial = np.asarray(spatial_attention, dtype=np.float64)
    special_entropy = -np.sum(special * np.log(np.clip(special, epsilon, 1.0)), axis=1)
    spatial_entropy = -np.sum(spatial * np.log(np.clip(spatial, epsilon, 1.0)), axis=1)
    return {
        "special_mean_attention": {
            name: float(value)
            for name, value in zip(special_token_names, np.mean(special, axis=0))
        },
        "special_mean_normalized_entropy": float(
            np.mean(special_entropy / np.log(special.shape[1]))
        ),
        "special_mean_max_weight": float(np.mean(np.max(special, axis=1))),
        "spatial_mean_normalized_entropy": float(
            np.mean(spatial_entropy / np.log(spatial.shape[1]))
        ),
        "spatial_mean_max_weight": float(np.mean(np.max(spatial, axis=1))),
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_function: torch.nn.Module,
    device: torch.device,
    amp_enabled: bool,
    scaler: Optional[torch.amp.GradScaler] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    gradient_clip: float = 0.0,
    collect_predictions: bool = False,
    max_batches: int = 0,
) -> Dict:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0}
    sample_count = 0
    prediction_batches: List[np.ndarray] = []
    target_batches: List[np.ndarray] = []
    index_batches: List[np.ndarray] = []
    special_attention_batches: List[np.ndarray] = []
    spatial_attention_batches: List[np.ndarray] = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            spatial_tokens, special_tokens, targets, indices = batch
            spatial_tokens = spatial_tokens.to(device, non_blocking=True)
            special_tokens = special_tokens.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if device.type == "cpu":
                spatial_tokens = spatial_tokens.float()
                special_tokens = special_tokens.float()
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                output = model(spatial_tokens, special_tokens)
                predictions = output["chip_probs"].float()
                components = loss_function.component_tensors(predictions, targets)
                loss = loss_function.loss_from_components(components)

            if training:
                if scaler is None:
                    raise ValueError("Training requiere GradScaler")
                scaler.scale(loss).backward()
                if gradient_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()

            batch_size = targets.shape[0]
            sample_count += batch_size
            totals["loss"] += float(loss.item()) * batch_size
            for name in components:
                totals.setdefault(name, 0.0)
                totals[name] += float(components[name].item()) * batch_size

            if collect_predictions:
                prediction_batches.append(predictions.detach().cpu().numpy())
                target_batches.append(targets.detach().cpu().numpy())
                index_batches.append(indices.detach().cpu().numpy())
                special_attention_batches.append(
                    output["special_attention"].detach().cpu().to(torch.float16).numpy()
                )
                spatial_attention_batches.append(
                    output["spatial_attention"].detach().cpu().to(torch.float16).numpy()
                )

    if sample_count <= 0:
        raise ValueError("No se proceso ningun batch")
    result = {name: value / sample_count for name, value in totals.items()}
    result["n"] = sample_count
    if collect_predictions:
        result["predictions"] = np.concatenate(prediction_batches)
        result["targets"] = np.concatenate(target_batches)
        result["indices"] = np.concatenate(index_batches)
        result["special_attention"] = np.concatenate(special_attention_batches)
        result["spatial_attention"] = np.concatenate(spatial_attention_batches)
    return result


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_epoch: int,
    best_validation_mae: float,
    model_config: Dict,
    class_names: Sequence[str],
    token_metadata: Dict,
    special_metadata: Dict,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation_mae": best_validation_mae,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "model_config": model_config,
            "class_names": list(class_names),
            "token_metadata": token_metadata,
            "special_metadata": special_metadata,
            "aggregation": "concat(attention_pool(special), attention_pool(spatial))",
        },
        path,
    )


def evaluate_and_export(
    split_name: str,
    loader: DataLoader,
    model: torch.nn.Module,
    loss_function: torch.nn.Module,
    device: torch.device,
    amp_enabled: bool,
    dataset: E2CachedSplitTokenDataset,
    directories: Dict[str, Path],
    max_batches: int = 0,
) -> Dict:
    result = run_epoch(
        model,
        loader,
        loss_function,
        device,
        amp_enabled,
        collect_predictions=True,
        max_batches=max_batches,
    )
    indices = result["indices"].astype(np.int64)
    records = [dataset.records[int(index)] for index in indices]
    metrics = compute_proportion_metrics(
        result["targets"],
        result["predictions"],
        dataset.class_names,
        [record["region"] for record in records],
    )
    metrics["loss"] = {
        "combined": result["loss"],
        "jensen_shannon": result["js"],
        "rmse_batch_average": result["rmse"],
        "mae_batch_average": result["mae"],
    }
    for name in ("smooth_l1", "class_bias"):
        if name in result:
            metrics["loss"][name] = result[name]
    metrics["attention"] = attention_diagnostics(
        result["special_attention"],
        result["spatial_attention"],
        dataset.special_token_names,
    )
    slug = split_name.lower().replace(" ", "_")
    save_metrics(metrics, directories["metrics"] / f"{slug}.json")
    np.savez_compressed(
        directories["predictions"] / f"{slug}.npz",
        indices=indices,
        sample_ids=np.asarray([record["sample_id"] for record in records]),
        regions=np.asarray([record["region"] for record in records]),
        targets=result["targets"].astype(np.float32),
        predictions=result["predictions"].astype(np.float32),
        special_attention=result["special_attention"].astype(np.float16),
        spatial_attention=result["spatial_attention"].astype(np.float16),
        token_grid=np.asarray(dataset.token_grid),
        special_token_names=np.asarray(dataset.special_token_names),
        class_names=np.asarray(dataset.class_names),
    )
    create_split_figures(
        result["targets"],
        result["predictions"],
        dataset.class_names,
        metrics,
        split_name,
        directories["figures"],
    )
    return metrics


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
    amp_enabled = device.type == "cuda" and not args.no_amp
    manifest_path = resolve_path(args.manifest)
    source_manifest_path = resolve_path(args.source_manifest)
    token_dir = resolve_path(args.token_dir)
    special_token_dir = resolve_path(args.special_token_dir)
    split_config_path = resolve_path(args.split_config)
    run_dir = resolve_path(args.runs_dir) / args.experiment_name
    directories = prepare_run_directories(run_dir)
    logger = configure_logger(run_dir / "training.log")
    started = time.perf_counter()

    try:
        split_config = json.loads(split_config_path.read_text(encoding="utf-8"))
        dataset = E2CachedSplitTokenDataset(
            manifest_path=manifest_path,
            token_dir=token_dir,
            special_token_dir=special_token_dir,
            source_manifest_path=source_manifest_path,
        )
        train_indices, validation_indices, test_indices = dataset.split_indices(
            split_config["validation_regions"],
            split_config["test_regions"],
        )
        train_loader, validation_loader, test_loader = create_loaders(
            dataset,
            train_indices,
            validation_indices,
            test_indices,
            args.batch_size,
            args.num_workers,
            args.balanced_sampler,
            args.seed,
            device.type == "cuda",
        )

        model_config = {
            "token_dim": dataset.token_dim,
            "num_classes": dataset.num_classes,
            "attention_hidden_dim": args.attention_hidden_dim,
            "head_hidden_dim": args.head_hidden_dim,
            "dropout": args.dropout,
        }
        model = E2SplitAttentionProportionModel(**model_config).to(device)
        loss_function = build_loss_function(args)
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
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        )

        config = {
            "experiment_name": args.experiment_name,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "paths": {
                "manifest": str(manifest_path),
                "source_manifest": str(source_manifest_path),
                "token_dir": str(token_dir),
                "special_token_dir": str(special_token_dir),
                "split_config": str(split_config_path),
                "run_dir": str(run_dir),
            },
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
            "device": str(device),
            "amp_enabled": amp_enabled,
            "seed": args.seed,
            "training": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "gradient_clip": args.gradient_clip,
                "balanced_sampler": args.balanced_sampler,
                "early_stopping_patience": args.early_stopping_patience,
                "early_stopping_min_delta": args.early_stopping_min_delta,
                "scheduler_patience": args.scheduler_patience,
                "scheduler_factor": args.scheduler_factor,
                "min_learning_rate": args.min_learning_rate,
                "max_train_batches": args.max_train_batches,
                "max_eval_batches": args.max_eval_batches,
            },
            "model": model_config,
            "trainable_parameters": trainable_parameters,
            "aggregation": {
                "special": "attention_pool([CLS, reg0, reg1, reg2, reg3])",
                "spatial": "attention_pool(196 patch tokens)",
                "fusion": "concat(special_summary, spatial_summary) -> MLP -> softmax",
                "token_grid": list(dataset.token_grid),
                "special_token_names": list(dataset.special_token_names),
            },
            "loss": {
                "type": args.loss_type,
                **loss_config(loss_function),
            },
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
            "token_metadata": dataset.token_metadata,
            "special_metadata": dataset.special_metadata,
            "evaluation": {
                "selection_metric": "validation_mae",
                "eval_checkpoint": args.eval_checkpoint,
                "skip_test": args.skip_test,
            },
        }
        (run_dir / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        shutil.copy2(split_config_path, run_dir / "split.json")
        shutil.copy2(dataset.token_metadata_path, run_dir / "token_metadata.json")
        shutil.copy2(
            dataset.special_metadata_path,
            run_dir / "special_token_metadata.json",
        )
        snapshot_training_source(directories["source_snapshot"])

        logger.info("Experimento: %s", args.experiment_name)
        logger.info(
            "Spatial tokens: shape=%s grid=%s dtype=%s",
            dataset.tokens.shape,
            dataset.token_grid,
            dataset.tokens.dtype,
        )
        logger.info(
            "Special tokens: shape=%s names=%s dtype=%s",
            dataset.special_tokens.shape,
            ",".join(dataset.special_token_names),
            dataset.special_tokens.dtype,
        )
        logger.info(
            "Muestras train=%d validation=%d test=%d",
            len(train_indices),
            len(validation_indices),
            len(test_indices),
        )
        logger.info(
            "Modelo split attention: %s parametros entrenables=%s AMP=%s",
            model_config,
            f"{trainable_parameters:,}",
            amp_enabled,
        )

        history: List[Dict] = []
        history_path = run_dir / "history.jsonl"
        best_epoch = 0
        best_validation_mae = float("inf")
        epochs_without_improvement = 0

        for epoch in range(1, args.epochs + 1):
            train_result = run_epoch(
                model,
                train_loader,
                loss_function,
                device,
                amp_enabled,
                scaler,
                optimizer,
                args.gradient_clip,
                max_batches=args.max_train_batches,
            )
            validation_result = run_epoch(
                model,
                validation_loader,
                loss_function,
                device,
                amp_enabled,
                max_batches=args.max_eval_batches,
            )
            scheduler.step(validation_result["mae"])
            current_lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "learning_rate": current_lr,
                "train_loss": train_result["loss"],
                "train_js": train_result["js"],
                "train_rmse": train_result["rmse"],
                "train_mae": train_result["mae"],
                "validation_loss": validation_result["loss"],
                "validation_js": validation_result["js"],
                "validation_rmse": validation_result["rmse"],
                "validation_mae": validation_result["mae"],
                "train_n": train_result["n"],
                "validation_n": validation_result["n"],
            }
            for name in ("smooth_l1", "class_bias"):
                if name in train_result:
                    row[f"train_{name}"] = train_result[name]
                if name in validation_result:
                    row[f"validation_{name}"] = validation_result[name]
            history.append(row)
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")

            improved = (
                validation_result["mae"]
                < best_validation_mae - args.early_stopping_min_delta
            )
            if improved:
                best_validation_mae = validation_result["mae"]
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(
                    directories["checkpoints"] / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best_epoch,
                    best_validation_mae,
                    model_config,
                    dataset.class_names,
                    dataset.token_metadata,
                    dataset.special_metadata,
                )
            else:
                epochs_without_improvement += 1

            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                logger.info(
                    (
                        "epoch=%03d train_loss=%.5f train_mae=%.5f "
                        "val_loss=%.5f val_mae=%.5f best=%03d lr=%.2e"
                    ),
                    epoch,
                    train_result["loss"],
                    train_result["mae"],
                    validation_result["loss"],
                    validation_result["mae"],
                    best_epoch,
                    current_lr,
                )

            if (
                args.early_stopping_patience > 0
                and epochs_without_improvement >= args.early_stopping_patience
            ):
                logger.info(
                    "Early stopping en epoca %d; mejor epoca %d",
                    epoch,
                    best_epoch,
                )
                break

        save_checkpoint(
            directories["checkpoints"] / "last.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            history[-1]["epoch"],
            best_epoch,
            best_validation_mae,
            model_config,
            dataset.class_names,
            dataset.token_metadata,
            dataset.special_metadata,
        )
        plot_training_history(history, directories["figures"] / "training_history.png")

        checkpoint_path = directories["checkpoints"] / f"{args.eval_checkpoint}.pt"
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        split_suffix = "" if args.eval_checkpoint == "best" else f"_{args.eval_checkpoint}"
        validation_split_name = f"validation{split_suffix}"
        test_split_name = f"test{split_suffix}"
        validation_metrics = evaluate_and_export(
            validation_split_name,
            validation_loader,
            model,
            loss_function,
            device,
            amp_enabled,
            dataset,
            directories,
            max_batches=args.max_eval_batches,
        )
        test_metrics = None
        if not args.skip_test:
            test_metrics = evaluate_and_export(
                test_split_name,
                test_loader,
                model,
                loss_function,
                device,
                amp_enabled,
                dataset,
                directories,
                max_batches=args.max_eval_batches,
            )

        summary = {
            "experiment_name": args.experiment_name,
            "best_epoch": best_epoch,
            "best_validation_mae": best_validation_mae,
            "completed_epochs": history[-1]["epoch"],
            "evaluated_checkpoint": args.eval_checkpoint,
            "evaluated_checkpoint_epoch": checkpoint["epoch"],
            "elapsed_seconds": time.perf_counter() - started,
            "validation": validation_metrics["overall"],
            "validation_attention": validation_metrics["attention"],
            "test": test_metrics["overall"] if test_metrics is not None else None,
            "test_attention": (
                test_metrics["attention"] if test_metrics is not None else None
            ),
        }
        save_metrics(summary, directories["metrics"] / "summary.json")
        write_experiment_summary(
            run_dir / "SUMMARY.md",
            args.experiment_name,
            best_epoch,
            validation_metrics,
            test_metrics,
            dataset.class_names,
            "omitido por --skip-test" if args.skip_test else "test exploratorio calculado",
        )
        if args.eval_checkpoint != "best":
            with (run_dir / "SUMMARY.md").open("a", encoding="utf-8") as handle:
                handle.write(
                    "\n## Checkpoint Evaluado\n\n"
                    f"- Checkpoint usado para metricas/predicciones: `{args.eval_checkpoint}`\n"
                    f"- Epoca evaluada: {checkpoint['epoch']}\n"
                    f"- Mejor epoca por validacion durante entrenamiento: {best_epoch}\n"
                    f"- Mejor validation MAE observado: {best_validation_mae:.6f}\n"
                )
        save_artifact_index(run_dir)
        logger.info(
            "Listo. best_epoch=%d eval_checkpoint=%s epoch=%d validation_mae=%.5f summary=%s",
            best_epoch,
            args.eval_checkpoint,
            checkpoint["epoch"],
            validation_metrics["overall"]["mae"],
            run_dir / "SUMMARY.md",
        )
    except Exception:
        logger.exception("Fallo el entrenamiento")
        save_artifact_index(run_dir)
        raise


if __name__ == "__main__":
    main()
