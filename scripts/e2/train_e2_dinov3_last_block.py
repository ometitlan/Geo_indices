"""Fine-tune the last DINOv3 ViT block for E2 chip proportions.

This script is intentionally separate from train_e2_split_attention_head.py.
The split-attention head trains on frozen cached tokens, so it cannot update
the DINOv3 backbone. Here we read NAIP chips, run the local DINOv3 model, keep
all backbone blocks frozen except the final block, and train the same
special/spatial attention aggregation head.
"""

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
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.windows import Window
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from transformers import AutoModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.e2_reports import (  # noqa: E402
    compute_proportion_metrics,
    create_split_figures,
    plot_training_history,
    save_metrics,
    write_experiment_summary,
)
from src.models.e1_vit import load_processor  # noqa: E402
from src.models.e2_split_attention_head import E2SplitAttentionProportionModel  # noqa: E402
from src.training.e2_losses import JensenShannonRMSEProportionLoss  # noqa: E402


DEFAULT_MANIFEST = "data/processed/e2/chips_e2_6class.jsonl"
DEFAULT_MODEL_DIR = "models/dinov3/dinov3-ViT-L14-tiny"
DEFAULT_SPLIT_CONFIG = "configs/e2/e2_6class_region_split_80_10_10_seed42.json"
DEFAULT_RUNS_DIR = "outputs/e2/runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Entrena proporciones E2 leyendo chips NAIP y descongelando solo "
            "el ultimo bloque DINOv3."
        )
    )
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--head-hidden-dim", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unfreeze-last-blocks", type=int, default=1)
    parser.add_argument("--freeze-final-norm", action="store_true")
    parser.add_argument("--js-weight", type=float, default=0.7)
    parser.add_argument("--rmse-weight", type=float, default=0.3)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--scheduler-patience", type=int, default=8)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--raster-cache-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--eval-checkpoint",
        choices=["best", "last"],
        default="last",
        help="Checkpoint usado para exportar metricas finales.",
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


def load_jsonl_records(path: Path) -> List[Dict]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


class E2NaipChipDataset(Dataset):
    """Read NAIP RGB chips lazily from the E2 JSONL manifest."""

    def __init__(self, manifest_path: Path, raster_cache_size: int = 32):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        if not self.manifest_path.exists():
            raise FileNotFoundError(self.manifest_path)
        self.records = load_jsonl_records(self.manifest_path)
        self.targets = np.asarray(
            [record["target"] for record in self.records],
            dtype=np.float32,
        )
        self.class_names = list(self.records[0]["target_names"])
        self.num_classes = len(self.class_names)
        self.raster_cache_size = max(1, int(raster_cache_size))
        self._sources: OrderedDict[str, rasterio.io.DatasetReader] = OrderedDict()
        self._validate()

    def _validate(self) -> None:
        if self.targets.shape != (len(self.records), self.num_classes):
            raise ValueError(f"Shape de targets inesperado: {self.targets.shape}")
        if not np.allclose(self.targets.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Los targets no suman 1")
        for index, record in enumerate(self.records[:10]):
            path = PROJECT_ROOT / record["naip_path"]
            if not path.exists():
                raise FileNotFoundError(f"NAIP no existe en fila {index}: {path}")

    def __len__(self) -> int:
        return len(self.records)

    def close(self) -> None:
        for source in self._sources.values():
            source.close()
        self._sources.clear()

    def _source(self, relative_path: str):
        source = self._sources.get(relative_path)
        if source is not None:
            self._sources.move_to_end(relative_path)
            return source
        path = PROJECT_ROOT / relative_path
        if not path.exists():
            raise FileNotFoundError(path)
        source = rasterio.open(path)
        self._sources[relative_path] = source
        if len(self._sources) > self.raster_cache_size:
            _, old_source = self._sources.popitem(last=False)
            old_source.close()
        return source

    @staticmethod
    def _read_chip(source, record: Dict) -> Image.Image:
        size = int(record["chip_size"])
        chip = source.read(
            [1, 2, 3],
            window=Window(
                int(record["col"]),
                int(record["row"]),
                size,
                size,
            ),
        )
        array = np.moveaxis(chip, 0, -1)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array, mode="RGB")

    def __getitem__(self, index: int):
        record = self.records[index]
        source = self._source(record["naip_path"])
        image = self._read_chip(source, record)
        target = torch.from_numpy(self.targets[index])
        return image, target, int(index)

    def split_indices(
        self,
        validation_regions: Sequence[str],
        test_regions: Sequence[str],
    ) -> Tuple[List[int], List[int], List[int]]:
        validation = set(validation_regions)
        test = set(test_regions)
        overlap = validation & test
        if overlap:
            raise ValueError(f"Regiones repetidas en validation y test: {sorted(overlap)}")
        known = {record["region"] for record in self.records}
        unknown = (validation | test) - known
        if unknown:
            raise ValueError(f"Regiones desconocidas en split: {sorted(unknown)}")

        train_indices: List[int] = []
        validation_indices: List[int] = []
        test_indices: List[int] = []
        for index, record in enumerate(self.records):
            region = record["region"]
            if region in validation:
                validation_indices.append(index)
            elif region in test:
                test_indices.append(index)
            else:
                train_indices.append(index)
        if not train_indices or not validation_indices or not test_indices:
            raise ValueError(
                "El split debe contener train, validation y test no vacios: "
                f"{len(train_indices)}, {len(validation_indices)}, {len(test_indices)}"
            )
        return train_indices, validation_indices, test_indices

    def region_counts(self, indices: Sequence[int]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for index in indices:
            region = self.records[index]["region"]
            counts[region] = counts.get(region, 0) + 1
        return dict(sorted(counts.items()))


class E2NaipCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        images, targets, indices = zip(*batch)
        inputs = self.processor(images=list(images), return_tensors="pt")
        return (
            inputs,
            torch.stack(list(targets), dim=0),
            torch.as_tensor(indices, dtype=torch.long),
        )


class E2DinoV3LastBlockProportionModel(torch.nn.Module):
    """DINOv3 backbone with only the final ViT block trainable."""

    def __init__(
        self,
        model_dir: Path,
        num_classes: int,
        attention_hidden_dim: int,
        head_hidden_dim: int,
        dropout: float,
        unfreeze_last_blocks: int = 1,
        unfreeze_final_norm: bool = True,
    ):
        super().__init__()
        self.model_dir = Path(model_dir)
        self.backbone = AutoModel.from_pretrained(self.model_dir)
        self.num_registers = int(getattr(self.backbone.config, "num_register_tokens", 0))
        self.image_size = int(getattr(self.backbone.config, "image_size", 224))
        self.patch_size = int(getattr(self.backbone.config, "patch_size", 16))
        self.grid_size = self.image_size // self.patch_size
        self.num_spatial_tokens = self.grid_size * self.grid_size
        self.special_count = 1 + self.num_registers
        self.token_dim = int(getattr(self.backbone.config, "hidden_size"))
        self.head = E2SplitAttentionProportionModel(
            token_dim=self.token_dim,
            num_classes=num_classes,
            attention_hidden_dim=attention_hidden_dim,
            head_hidden_dim=head_hidden_dim,
            dropout=dropout,
        )
        self._freeze_then_unfreeze(unfreeze_last_blocks, unfreeze_final_norm)

    def _freeze_then_unfreeze(
        self,
        unfreeze_last_blocks: int,
        unfreeze_final_norm: bool,
    ) -> None:
        if unfreeze_last_blocks < 0:
            raise ValueError("--unfreeze-last-blocks debe ser >= 0")
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        if unfreeze_last_blocks > 0:
            if not hasattr(self.backbone, "layer"):
                raise RuntimeError(
                    "El modelo DINOv3 local no expone backbone.layer; "
                    "no puedo descongelar el ultimo bloque con seguridad."
                )
            layers = self.backbone.layer
            if unfreeze_last_blocks > len(layers):
                raise ValueError(
                    f"Se pidieron {unfreeze_last_blocks} bloques, pero hay {len(layers)}"
                )
            for block in layers[-unfreeze_last_blocks:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True

        if unfreeze_final_norm and hasattr(self.backbone, "norm"):
            for parameter in self.backbone.norm.parameters():
                parameter.requires_grad = True

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        outputs = self.backbone(**inputs)
        hidden = outputs.last_hidden_state
        special_tokens = hidden[:, : self.special_count, :]
        spatial_start = self.special_count
        spatial_end = spatial_start + self.num_spatial_tokens
        spatial_tokens = hidden[:, spatial_start:spatial_end, :]
        if spatial_tokens.shape[1] != self.num_spatial_tokens:
            raise RuntimeError(
                f"Tokens espaciales inesperados: {spatial_tokens.shape}; "
                f"esperado {self.num_spatial_tokens}"
            )
        return self.head(spatial_tokens, special_tokens)

    def trainable_parameter_names(self) -> List[str]:
        return [
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        ]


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
    logger = logging.getLogger("e2_dinov3_last_block_training")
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
        Path("scripts/e2/train_e2_dinov3_last_block.py"),
        Path("src/models/e2_split_attention_head.py"),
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
    dataset: E2NaipChipDataset,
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
    dataset: E2NaipChipDataset,
    processor,
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
    test_indices: Sequence[int],
    batch_size: int,
    num_workers: int,
    balanced_sampler: bool,
    seed: int,
    pin_memory: bool,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    collate = E2NaipCollator(processor)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "collate_fn": collate,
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


def move_inputs_to_device(
    inputs: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in inputs.items()
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_function: JensenShannonRMSEProportionLoss,
    device: torch.device,
    amp_enabled: bool,
    scaler: Optional[torch.amp.GradScaler] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    gradient_clip: float = 0.0,
    gradient_accumulation_steps: int = 1,
    collect_predictions: bool = False,
    max_batches: int = 0,
) -> Dict:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "js": 0.0, "rmse": 0.0, "mae": 0.0}
    sample_count = 0
    prediction_batches: List[np.ndarray] = []
    target_batches: List[np.ndarray] = []
    index_batches: List[np.ndarray] = []
    special_attention_batches: List[np.ndarray] = []
    spatial_attention_batches: List[np.ndarray] = []
    accumulation = max(1, int(gradient_accumulation_steps))
    total_batches = len(loader) if max_batches <= 0 else min(len(loader), max_batches)

    if training:
        if scaler is None:
            raise ValueError("Training requiere GradScaler")
        optimizer.zero_grad(set_to_none=True)

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            inputs, targets, indices = batch
            inputs = move_inputs_to_device(inputs, device)
            targets = targets.to(device, non_blocking=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                output = model(inputs)
                predictions = output["chip_probs"].float()
                components = loss_function.component_tensors(predictions, targets)
                loss = (
                    loss_function.js_weight * components["js"]
                    + loss_function.rmse_weight * components["rmse"]
                )

            if training:
                scaled_loss = loss / accumulation
                scaler.scale(scaled_loss).backward()
                should_step = (
                    (batch_index + 1) % accumulation == 0
                    or (batch_index + 1) == total_batches
                )
                if should_step:
                    if gradient_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [
                                parameter
                                for parameter in model.parameters()
                                if parameter.requires_grad
                            ],
                            gradient_clip,
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

            batch_size = targets.shape[0]
            sample_count += batch_size
            totals["loss"] += float(loss.item()) * batch_size
            for name in ("js", "rmse", "mae"):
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
            "aggregation": "concat(attention_pool(special), attention_pool(spatial))",
            "fine_tuning": "frozen DINOv3 except final block(s) and optional final norm",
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
    dataset: E2NaipChipDataset,
    directories: Dict[str, Path],
    token_grid: Sequence[int],
    special_token_names: Sequence[str],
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
    metrics["attention"] = attention_diagnostics(
        result["special_attention"],
        result["spatial_attention"],
        special_token_names,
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
        token_grid=np.asarray(token_grid),
        special_token_names=np.asarray(special_token_names),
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
                    "path": str(path.relative_to(run_dir)),
                    "bytes": path.stat().st_size,
                }
            )
    (run_dir / "artifacts.json").write_text(
        json.dumps(artifacts, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size debe ser >= 1")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps debe ser >= 1")

    started = time.perf_counter()
    set_seed(args.seed)
    manifest_path = resolve_path(args.manifest)
    model_dir = resolve_path(args.model_dir)
    split_config_path = resolve_path(args.split_config)
    runs_dir = resolve_path(args.runs_dir)
    run_dir = runs_dir / args.experiment_name
    directories = prepare_run_directories(run_dir)
    logger = configure_logger(run_dir / "train.log")

    try:
        if not model_dir.exists():
            raise FileNotFoundError(model_dir)
        if not split_config_path.exists():
            raise FileNotFoundError(split_config_path)

        device = choose_device(args.device)
        amp_enabled = device.type == "cuda" and not args.no_amp
        processor = load_processor(model_dir)
        dataset = E2NaipChipDataset(
            manifest_path=manifest_path,
            raster_cache_size=args.raster_cache_size,
        )
        split_config = json.loads(split_config_path.read_text(encoding="utf-8"))
        train_indices, validation_indices, test_indices = dataset.split_indices(
            split_config["validation_regions"],
            split_config["test_regions"],
        )
        train_loader, validation_loader, test_loader = create_loaders(
            dataset,
            processor,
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
            "model_dir": str(model_dir),
            "num_classes": dataset.num_classes,
            "attention_hidden_dim": args.attention_hidden_dim,
            "head_hidden_dim": args.head_hidden_dim,
            "dropout": args.dropout,
            "unfreeze_last_blocks": args.unfreeze_last_blocks,
            "unfreeze_final_norm": not args.freeze_final_norm,
        }
        model = E2DinoV3LastBlockProportionModel(**model_config).to(device)
        loss_function = JensenShannonRMSEProportionLoss(
            js_weight=args.js_weight,
            rmse_weight=args.rmse_weight,
        )
        backbone_params = [
            parameter
            for parameter in model.backbone.parameters()
            if parameter.requires_grad
        ]
        head_params = [
            parameter
            for parameter in model.head.parameters()
            if parameter.requires_grad
        ]
        optimizer = AdamW(
            [
                {
                    "params": backbone_params,
                    "lr": args.backbone_learning_rate,
                    "name": "dinov3_last_block",
                },
                {
                    "params": head_params,
                    "lr": args.head_learning_rate,
                    "name": "split_attention_head",
                },
            ],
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
        trainable_names = model.trainable_parameter_names()
        trainable_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        special_token_names = ["cls"] + [
            f"register_{index}" for index in range(model.num_registers)
        ]
        token_grid = [model.grid_size, model.grid_size]

        config = {
            "experiment_name": args.experiment_name,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "paths": {
                "manifest": str(manifest_path),
                "model_dir": str(model_dir),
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
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "effective_batch_size": (
                    args.batch_size * args.gradient_accumulation_steps
                ),
                "save_last_every_epoch": True,
                "backbone_learning_rate": args.backbone_learning_rate,
                "head_learning_rate": args.head_learning_rate,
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
            "model": {
                **model_config,
                "token_dim": model.token_dim,
                "image_size": model.image_size,
                "patch_size": model.patch_size,
                "token_grid": token_grid,
                "special_token_names": special_token_names,
                "trainable_parameter_count": trainable_parameters,
                "trainable_parameter_names": trainable_names,
            },
            "aggregation": {
                "special": "attention_pool([CLS, reg0, reg1, reg2, reg3])",
                "spatial": "attention_pool(196 patch tokens)",
                "fusion": "concat(special_summary, spatial_summary) -> MLP -> softmax",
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
        snapshot_training_source(directories["source_snapshot"])

        logger.info("Experimento: %s", args.experiment_name)
        logger.info(
            "Muestras train=%d validation=%d test=%d",
            len(train_indices),
            len(validation_indices),
            len(test_indices),
        )
        logger.info(
            "DINOv3: image=%d patch=%d grid=%s hidden=%d registers=%d",
            model.image_size,
            model.patch_size,
            token_grid,
            model.token_dim,
            model.num_registers,
        )
        logger.info(
            "Parametros entrenables=%s backbone=%s head=%s AMP=%s",
            f"{trainable_parameters:,}",
            f"{sum(p.numel() for p in backbone_params):,}",
            f"{sum(p.numel() for p in head_params):,}",
            amp_enabled,
        )
        logger.info(
            "Primeros parametros entrenables: %s",
            ", ".join(trainable_names[:24]),
        )

        history: List[Dict] = []
        history_path = run_dir / "history.jsonl"
        best_epoch = 0
        best_validation_mae = float("inf")
        epochs_without_improvement = 0
        interrupted = False

        try:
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
                    args.gradient_accumulation_steps,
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
                row = {
                    "epoch": epoch,
                    "backbone_learning_rate": optimizer.param_groups[0]["lr"],
                    "head_learning_rate": optimizer.param_groups[1]["lr"],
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
                    )
                else:
                    epochs_without_improvement += 1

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
                )

                if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                    logger.info(
                        (
                            "epoch=%03d train_loss=%.5f train_mae=%.5f "
                            "val_loss=%.5f val_mae=%.5f best=%03d lr_backbone=%.2e lr_head=%.2e"
                        ),
                        epoch,
                        train_result["loss"],
                        train_result["mae"],
                        validation_result["loss"],
                        validation_result["mae"],
                        best_epoch,
                        optimizer.param_groups[0]["lr"],
                        optimizer.param_groups[1]["lr"],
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
        except KeyboardInterrupt:
            interrupted = True
            logger.warning(
                "Entrenamiento interrumpido. Se evaluara el ultimo checkpoint "
                "completo disponible si existe."
            )

        if not history:
            raise RuntimeError("No hay epocas completas para evaluar")

        last_checkpoint = directories["checkpoints"] / "last.pt"
        if not last_checkpoint.exists():
            save_checkpoint(
                last_checkpoint,
                model,
                optimizer,
                scheduler,
                scaler,
                history[-1]["epoch"],
                best_epoch,
                best_validation_mae,
                model_config,
                dataset.class_names,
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
            token_grid,
            special_token_names,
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
                token_grid,
                special_token_names,
                max_batches=args.max_eval_batches,
            )

        summary = {
            "experiment_name": args.experiment_name,
            "best_epoch": best_epoch,
            "best_validation_mae": best_validation_mae,
            "completed_epochs": history[-1]["epoch"],
            "interrupted": interrupted,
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
        with (run_dir / "SUMMARY.md").open("a", encoding="utf-8") as handle:
            handle.write(
                "\n## Fine Tuning DINOv3\n\n"
                f"- Checkpoint usado para metricas/predicciones: `{args.eval_checkpoint}`\n"
                f"- Epoca evaluada: {checkpoint['epoch']}\n"
                f"- Mejor epoca por validacion durante entrenamiento: {best_epoch}\n"
                f"- Mejor validation MAE observado: {best_validation_mae:.6f}\n"
                f"- Entrenamiento interrumpido: {interrupted}\n"
                f"- Bloques DINOv3 descongelados: ultimos {args.unfreeze_last_blocks}\n"
                f"- Norm final descongelado: {not args.freeze_final_norm}\n"
                f"- LR backbone: {args.backbone_learning_rate:g}\n"
                f"- LR head: {args.head_learning_rate:g}\n"
            )
        save_artifact_index(run_dir)
        dataset.close()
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
