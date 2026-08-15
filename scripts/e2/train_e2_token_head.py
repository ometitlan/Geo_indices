"""Train a shared token classifier using chip-level proportion supervision."""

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
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.e2_features import E2CachedTokenDataset, E2CachedTokenGlobalDataset
from src.evaluation.e2_reports import (
    compute_proportion_metrics,
    compute_token_diagnostics,
    create_split_figures,
    plot_token_map_examples,
    plot_training_history,
    save_metrics,
    write_experiment_summary,
)
from src.models.e2_token_head import E2TokenProportionModel
from src.training.e2_losses import JensenShannonRMSEProportionLoss


DEFAULT_MANIFEST = "data/processed/e2/chips_e2_6class.jsonl"
DEFAULT_TOKEN_DIR = "data/processed/e2/features/e2_6class_dinov3_vits14_tokens"
DEFAULT_SPLIT_CONFIG = "configs/e2/e2_6class_reference_split.json"
DEFAULT_RUNS_DIR = "outputs/e2/runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Clasifica cada token DINOv3 y promedia sus probabilidades para "
            "reconstruir la proporcion del chip."
        )
    )
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    parser.add_argument(
        "--global-feature-dir",
        default=None,
        help=(
            "Activa contexto global usando el cache enhanced DINOv3 alineado "
            "con los tokens."
        ),
    )
    parser.add_argument(
        "--global-feature-blocks",
        default="pooler,mean,max,std",
        help=(
            "Bloques del cache enhanced usados por la rama global. Opciones: "
            "pooler, mean, max, std, all. Se pueden combinar con comas."
        ),
    )
    parser.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--global-fusion",
        choices=["prior", "channel_gate"],
        default="prior",
        help=(
            "'prior' suma un sesgo global de clase a todos los tokens; "
            "'channel_gate' usa el global para modular canales ocultos locales."
        ),
    )
    parser.add_argument("--global-hidden-dim", type=int, default=128)
    parser.add_argument("--global-max-scale", type=float, default=0.5)
    parser.add_argument("--global-initial-scale", type=float, default=0.1)
    parser.add_argument("--js-weight", type=float, default=0.7)
    parser.add_argument("--rmse-weight", type=float, default=0.3)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="0 desactiva early stopping; best.pt siempre usa validation MAE.",
    )
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--scheduler-patience", type=int, default=8)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Desactiva precision mixta en CUDA.",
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
    logger = logging.getLogger("e2_token_training")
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
        Path("scripts/e2/train_e2_token_head.py"),
        Path("scripts/e2/extract_e2_token_features.py"),
        Path("src/data/e2_features.py"),
        Path("src/models/e2_token_head.py"),
        Path("src/models/dinov3.py"),
        Path("src/training/e2_losses.py"),
        Path("src/evaluation/e2_reports.py"),
    ]
    for relative_path in relative_paths:
        source = PROJECT_ROOT / relative_path
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def create_train_sampler(
    dataset: E2CachedTokenDataset,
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
    dataset: E2CachedTokenDataset,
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
    loss_function: JensenShannonRMSEProportionLoss,
    device: torch.device,
    amp_enabled: bool,
    scaler: Optional[torch.amp.GradScaler] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    gradient_clip: float = 0.0,
    collect_predictions: bool = False,
) -> Dict:
    training = optimizer is not None
    model.train(training)
    totals = {
        "loss": 0.0,
        "js": 0.0,
        "rmse": 0.0,
        "mae": 0.0,
        "token_entropy": 0.0,
        "token_confidence": 0.0,
        "within_chip_probability_std": 0.0,
        "hard_token_occupancy_mae": 0.0,
        "soft_hard_occupancy_gap": 0.0,
    }
    conditional_totals = {
        "pure_token_agreement": 0.0,
        "mixed_hard_token_occupancy_mae": 0.0,
        "mixed_unique_argmax_classes": 0.0,
    }
    conditional_counts = {"pure": 0, "mixed": 0}
    sample_count = 0
    prediction_batches: List[np.ndarray] = []
    token_prediction_batches: List[np.ndarray] = []
    target_batches: List[np.ndarray] = []
    index_batches: List[np.ndarray] = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            if len(batch) == 4:
                tokens, global_features, targets, indices = batch
                global_features = global_features.to(device, non_blocking=True)
            elif len(batch) == 3:
                tokens, targets, indices = batch
                global_features = None
            else:
                raise ValueError(f"Batch inesperado con {len(batch)} elementos")
            tokens = tokens.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if device.type == "cpu":
                tokens = tokens.float()
                if global_features is not None:
                    global_features = global_features.float()
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                output = model(tokens, global_features)
                chip_predictions = output["chip_probs"].float()
                components = loss_function.component_tensors(
                    chip_predictions,
                    targets,
                )
                loss = (
                    loss_function.js_weight * components["js"]
                    + loss_function.rmse_weight * components["rmse"]
                )

            if training:
                if scaler is None:
                    raise ValueError("Training requiere GradScaler")
                scaler.scale(loss).backward()
                if gradient_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()

            batch_size = tokens.shape[0]
            sample_count += batch_size
            totals["loss"] += float(loss.item()) * batch_size
            for name in ("js", "rmse", "mae"):
                totals[name] += float(components[name].item()) * batch_size

            with torch.no_grad():
                token_probs = output["token_probs"].detach().float()
                token_classes = token_probs.argmax(dim=-1)
                hard_occupancy = F.one_hot(
                    token_classes,
                    num_classes=token_probs.shape[-1],
                ).float().mean(dim=1)
                normalized_entropy = -(
                    token_probs
                    * torch.log(token_probs.clamp_min(1e-12))
                ).sum(dim=-1) / np.log(token_probs.shape[-1])
                within_chip_std = token_probs.std(
                    dim=1,
                    unbiased=False,
                ).mean(dim=1)
                hard_occupancy_mae = torch.abs(
                    hard_occupancy - targets
                ).mean(dim=1)
                soft_hard_gap = torch.abs(
                    hard_occupancy - chip_predictions
                ).mean(dim=1)
                unique_argmax_classes = (hard_occupancy > 0).sum(dim=1).float()

                totals["token_entropy"] += float(
                    normalized_entropy.mean(dim=1).sum().item()
                )
                totals["token_confidence"] += float(
                    token_probs.max(dim=-1).values.mean(dim=1).sum().item()
                )
                totals["within_chip_probability_std"] += float(
                    within_chip_std.sum().item()
                )
                totals["hard_token_occupancy_mae"] += float(
                    hard_occupancy_mae.sum().item()
                )
                totals["soft_hard_occupancy_gap"] += float(
                    soft_hard_gap.sum().item()
                )

                purity, dominant_target = targets.max(dim=1)
                pure = purity >= 0.98
                if pure.any():
                    pure_agreement = (
                        token_classes[pure]
                        == dominant_target[pure, None]
                    ).float().mean(dim=1)
                    conditional_totals["pure_token_agreement"] += float(
                        pure_agreement.sum().item()
                    )
                    conditional_counts["pure"] += int(pure.sum().item())

                mixed = purity < 0.8
                if mixed.any():
                    conditional_totals[
                        "mixed_hard_token_occupancy_mae"
                    ] += float(hard_occupancy_mae[mixed].sum().item())
                    conditional_totals[
                        "mixed_unique_argmax_classes"
                    ] += float(unique_argmax_classes[mixed].sum().item())
                    conditional_counts["mixed"] += int(mixed.sum().item())

            if collect_predictions:
                prediction_batches.append(chip_predictions.detach().cpu().numpy())
                token_prediction_batches.append(
                    output["token_probs"].detach().cpu().to(torch.float16).numpy()
                )
                target_batches.append(targets.detach().cpu().numpy())
                index_batches.append(indices.detach().cpu().numpy())

    result = {name: value / sample_count for name, value in totals.items()}
    result["pure_token_agreement"] = (
        conditional_totals["pure_token_agreement"] / conditional_counts["pure"]
        if conditional_counts["pure"]
        else None
    )
    for name in (
        "mixed_hard_token_occupancy_mae",
        "mixed_unique_argmax_classes",
    ):
        result[name] = (
            conditional_totals[name] / conditional_counts["mixed"]
            if conditional_counts["mixed"]
            else None
        )
    result["pure_chip_count"] = conditional_counts["pure"]
    result["mixed_chip_count"] = conditional_counts["mixed"]
    result["global_scale"] = float(model.global_scale().detach().cpu().item())
    result["n"] = sample_count
    if collect_predictions:
        result["predictions"] = np.concatenate(prediction_batches)
        result["token_predictions"] = np.concatenate(token_prediction_batches)
        result["targets"] = np.concatenate(target_batches)
        result["indices"] = np.concatenate(index_batches)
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
            "aggregation": "mean(softmax(token_logits), dim=tokens)",
        },
        path,
    )


def evaluate_and_export(
    split_name: str,
    loader: DataLoader,
    model: torch.nn.Module,
    loss_function: JensenShannonRMSEProportionLoss,
    device: torch.device,
    amp_enabled: bool,
    dataset: E2CachedTokenDataset,
    directories: Dict[str, Path],
) -> Dict:
    result = run_epoch(
        model,
        loader,
        loss_function,
        device,
        amp_enabled,
        None,
        collect_predictions=True,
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
    metrics["token_diagnostics"] = compute_token_diagnostics(
        result["token_predictions"],
        result["targets"],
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
        token_predictions=result["token_predictions"].astype(np.float16),
        token_grid=np.asarray(dataset.token_grid),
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
    plot_token_map_examples(
        targets=result["targets"],
        predictions=result["predictions"],
        token_predictions=result["token_predictions"],
        indices=indices,
        records=dataset.records,
        class_names=dataset.class_names,
        token_grid=dataset.token_grid,
        project_root=PROJECT_ROOT,
        split_name=split_name,
        path=directories["figures"] / f"{slug}_token_maps.png",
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
    token_dir = resolve_path(args.token_dir)
    global_feature_dir = (
        resolve_path(args.global_feature_dir)
        if args.global_feature_dir
        else None
    )
    split_config_path = resolve_path(args.split_config)
    run_dir = resolve_path(args.runs_dir) / args.experiment_name
    directories = prepare_run_directories(run_dir)
    logger = configure_logger(run_dir / "training.log")
    started = time.perf_counter()

    try:
        split_config = json.loads(split_config_path.read_text(encoding="utf-8"))
        if global_feature_dir is not None:
            dataset = E2CachedTokenGlobalDataset(
                manifest_path,
                token_dir,
                global_feature_dir,
            )
        else:
            dataset = E2CachedTokenDataset(manifest_path, token_dir)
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
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "global_dim": (
                dataset.global_dim
                if isinstance(dataset, E2CachedTokenGlobalDataset)
                else 0
            ),
            "global_hidden_dim": args.global_hidden_dim,
            "global_max_scale": args.global_max_scale,
            "global_initial_scale": args.global_initial_scale,
            "global_fusion": args.global_fusion,
            "global_feature_blocks": args.global_feature_blocks,
        }
        model = E2TokenProportionModel(**model_config).to(device)
        loss_function = JensenShannonRMSEProportionLoss(
            js_weight=args.js_weight,
            rmse_weight=args.rmse_weight,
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
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )

        config = {
            "experiment_name": args.experiment_name,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "paths": {
                "manifest": str(manifest_path),
                "token_dir": str(token_dir),
                "global_feature_dir": (
                    str(global_feature_dir) if global_feature_dir else None
                ),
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
            },
            "model": model_config,
            "trainable_parameters": trainable_parameters,
            "aggregation": {
                "instance": "one contextualized DINOv3 spatial token",
                "local_prediction": (
                    (
                        "softmax(shared_head(token) + bounded_global_prior)"
                        if args.global_fusion == "prior"
                        else "softmax(classifier(channel_gate(shared_hidden(token))))"
                    )
                    if global_feature_dir
                    else "softmax(shared_head(token))"
                ),
                "chip_prediction": "mean(local_prediction, dim=tokens)",
                "token_grid": list(dataset.token_grid),
                "global_context": (
                    {
                        "fusion": args.global_fusion,
                        "descriptor": (
                            " + ".join(model.global_feature_block_names)
                        ),
                        "feature_blocks": list(model.global_feature_block_names),
                        "normalization": "LayerNorm per DINOv3 feature block",
                        "shared_across_tokens": args.global_fusion == "prior",
                        "max_scale": args.global_max_scale,
                        "initial_scale": args.global_initial_scale,
                    }
                    if global_feature_dir
                    else None
                ),
            },
            "loss": {
                "name": "JensenShannonRMSEProportionLoss",
                "js_weight": loss_function.js_weight,
                "rmse_weight": loss_function.rmse_weight,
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
            "token_metadata": dataset.metadata,
            "global_feature_metadata": (
                dataset.global_metadata
                if isinstance(dataset, E2CachedTokenGlobalDataset)
                else None
            ),
            "evaluation": {
                "selection_metric": "validation_mae",
                "skip_test": args.skip_test,
            },
        }
        (run_dir / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        shutil.copy2(split_config_path, run_dir / "split.json")
        shutil.copy2(dataset.metadata_path, run_dir / "token_metadata.json")
        if isinstance(dataset, E2CachedTokenGlobalDataset):
            shutil.copy2(
                dataset.global_metadata_path,
                run_dir / "global_feature_metadata.json",
            )
        snapshot_training_source(directories["source_snapshot"])

        logger.info("Experimento: %s", args.experiment_name)
        logger.info(
            "Tokens: shape=%s grid=%s dtype=%s",
            dataset.tokens.shape,
            dataset.token_grid,
            dataset.tokens.dtype,
        )
        logger.info(
            "Muestras train=%d validation=%d test=%d",
            len(train_indices),
            len(validation_indices),
            len(test_indices),
        )
        logger.info(
            "Cabeza token-level: %s parametros entrenables=%s AMP=%s",
            model_config,
            f"{trainable_parameters:,}",
            amp_enabled,
        )
        if isinstance(dataset, E2CachedTokenGlobalDataset):
            logger.info(
                (
                    "Contexto global: shape=%s dtype=%s bloques=%s "
                    "escala_inicial=%.3f max=%.3f"
                ),
                dataset.global_features.shape,
                dataset.global_features.dtype,
                ",".join(model.global_feature_block_names),
                args.global_initial_scale,
                args.global_max_scale,
            )

        history: List[Dict] = []
        history_path = run_dir / "history.jsonl"
        best_validation_mae = float("inf")
        best_epoch = 0
        stale_epochs = 0
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            train_result = run_epoch(
                model,
                train_loader,
                loss_function,
                device,
                amp_enabled,
                scaler,
                optimizer,
                args.gradient_clip,
            )
            validation_result = run_epoch(
                model,
                validation_loader,
                loss_function,
                device,
                amp_enabled,
                None,
            )
            validation_mae = validation_result["mae"]
            scheduler.step(validation_mae)
            improved = (
                best_validation_mae - validation_mae
            ) > args.early_stopping_min_delta
            if improved:
                best_validation_mae = validation_mae
                best_epoch = epoch
                stale_epochs = 0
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
                    dataset.metadata,
                )
            else:
                stale_epochs += 1

            row = {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "train_js": train_result["js"],
                "train_rmse": train_result["rmse"],
                "train_mae": train_result["mae"],
                "validation_loss": validation_result["loss"],
                "validation_js": validation_result["js"],
                "validation_rmse": validation_result["rmse"],
                "validation_mae": validation_mae,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "global_scale": validation_result["global_scale"],
                "improved": improved,
                "seconds": time.perf_counter() - epoch_started,
            }
            for metric_name in (
                "token_entropy",
                "token_confidence",
                "within_chip_probability_std",
                "hard_token_occupancy_mae",
                "soft_hard_occupancy_gap",
                "pure_token_agreement",
                "mixed_hard_token_occupancy_mae",
                "mixed_unique_argmax_classes",
            ):
                row[f"train_{metric_name}"] = train_result[metric_name]
                row[f"validation_{metric_name}"] = validation_result[metric_name]
            history.append(row)
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            save_checkpoint(
                directories["checkpoints"] / "last.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_epoch,
                best_validation_mae,
                model_config,
                dataset.class_names,
                dataset.metadata,
            )
            logger.info(
                "Epoca %03d | train loss %.5f MAE %.5f | val loss %.5f MAE %.5f "
                "| global %.3f | lr %.2e | mejor=%s | %.1fs",
                epoch,
                train_result["loss"],
                train_result["mae"],
                validation_result["loss"],
                validation_mae,
                validation_result["global_scale"],
                optimizer.param_groups[0]["lr"],
                improved,
                row["seconds"],
            )
            if (
                args.early_stopping_patience > 0
                and stale_epochs >= args.early_stopping_patience
            ):
                logger.info("Early stopping tras %d epocas sin mejora.", stale_epochs)
                break

        plot_training_history(history, directories["figures"] / "training_history.png")
        checkpoint = torch.load(
            directories["checkpoints"] / "best.pt",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Evaluando best.pt de epoca %d", checkpoint["epoch"])
        validation_metrics = evaluate_and_export(
            "validation",
            validation_loader,
            model,
            loss_function,
            device,
            amp_enabled,
            dataset,
            directories,
        )
        test_metrics = None
        if not args.skip_test:
            test_metrics = evaluate_and_export(
                "test",
                test_loader,
                model,
                loss_function,
                device,
                amp_enabled,
                dataset,
                directories,
            )

        elapsed_seconds = time.perf_counter() - started
        summary = {
            "experiment_name": args.experiment_name,
            "status": "completed",
            "best_epoch": int(checkpoint["epoch"]),
            "global_scale": float(model.global_scale().detach().cpu().item()),
            "epochs_ran": len(history),
            "validation": validation_metrics["overall"],
            "validation_token_diagnostics": validation_metrics["token_diagnostics"],
            "test": test_metrics["overall"] if test_metrics is not None else None,
            "test_token_diagnostics": (
                test_metrics["token_diagnostics"] if test_metrics is not None else None
            ),
            "elapsed_seconds": elapsed_seconds,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_metrics(summary, directories["metrics"] / "summary.json")
        write_experiment_summary(
            run_dir / "summary.md",
            args.experiment_name,
            int(checkpoint["epoch"]),
            validation_metrics,
            test_metrics,
            dataset.class_names,
            split_config.get("status", "unspecified"),
        )
        with (run_dir / "summary.md").open("a", encoding="utf-8") as handle:
            diagnostics = validation_metrics["token_diagnostics"]
            handle.write(
                "\n## Diagnosticos token-level\n\n"
                "No son metricas de exactitud espacial porque no existe ground truth por token.\n\n"
                f"- Entropia normalizada media: "
                f"{diagnostics['mean_normalized_token_entropy']:.4f}\n"
                f"- Confianza maxima media: "
                f"{diagnostics['mean_token_confidence']:.4f}\n"
                f"- Clases argmax unicas por chip: "
                f"{diagnostics['mean_unique_argmax_classes_per_chip']:.4f}\n"
                f"- Chips con una sola clase argmax: "
                f"{diagnostics['single_argmax_class_chip_fraction']:.4f}\n"
                f"- MAE del histograma duro de tokens: "
                f"{diagnostics['hard_token_occupancy_mae']:.4f}\n"
                f"- Acuerdo de tokens en chips con pureza >= 0.98: "
                f"{diagnostics['pure_token_agreement']:.4f}\n"
                f"- MAE duro en chips mixtos: "
                f"{diagnostics['mixed_hard_token_occupancy_mae']:.4f}\n"
                f"- Clases argmax por chip mixto: "
                f"{diagnostics['mixed_mean_unique_argmax_classes']:.4f}\n"
            )
            if global_feature_dir is not None:
                handle.write(
                    "\n## Contexto global\n\n"
                    f"- Fusion: {args.global_fusion}\n"
                    f"- Bloques usados: "
                    f"{', '.join(model.global_feature_block_names)}\n"
                    f"- Escala residual aprendida: "
                    f"{summary['global_scale']:.4f}\n"
                    f"- Limite configurado: {args.global_max_scale:.4f}\n"
                )
                if args.global_fusion == "prior":
                    handle.write(
                        "- El mismo prior de clase se suma a todos los tokens "
                        "antes del softmax.\n"
                    )
                else:
                    handle.write(
                        "- El descriptor global modula canales ocultos locales "
                        "antes del clasificador final.\n"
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
