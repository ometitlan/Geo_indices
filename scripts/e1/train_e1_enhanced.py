"""Train E1 chip-level DINOv3 baseline.

The model predicts one class distribution per NAIP chip and compares it against
the area-weighted NLCD target from the manifest. The number of classes is read
from the manifest's target_names field.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.e1_chips import E1ChipDataset, E1ProcessorCollate
from src.models.e1_vit import E1DinoV3ProportionModel, VALID_HEAD_TYPES, load_processor
from src.training.e1_losses import KLRMSEProportionLoss


def parse_args():
    parser = argparse.ArgumentParser(description="Train E1 DINOv3 chip-level baseline.")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "processed" / "e1" / "chips.jsonl")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models" / "dinov3" / "dinov3-ViT-L14-tiny")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "e1" / "runs" / "e1_enhanced")
    parser.add_argument("--feature-mode", choices=["simple", "enhanced"], default="enhanced")
    parser.add_argument("--head-type", choices=sorted(VALID_HEAD_TYPES), default="residual")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--rmse-weight", type=float, default=0.5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--residual-blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument(
        "--balanced-sampler",
        action="store_true",
        help="Sample train chips with inverse frequency by dominant target class.",
    )
    parser.add_argument(
        "--val-regions",
        default="",
        help="Comma-separated region names for geographic validation split. Default: random chip split.",
    )
    parser.add_argument(
        "--test-regions",
        default="",
        help="Comma-separated region names for held-out test split evaluated after training.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def split_indices(n_items: int, val_fraction: float, seed: int) -> Tuple[list, list]:
    indices = list(range(n_items))
    rng = random.Random(seed)
    rng.shuffle(indices)
    if n_items < 2 or val_fraction <= 0:
        return indices, []
    n_val = max(1, int(round(n_items * val_fraction)))
    n_val = min(n_val, n_items - 1)
    return indices[n_val:], indices[:n_val]


def parse_region_list(raw: str) -> set:
    return {item.strip() for item in str(raw or "").split(",") if item.strip()}


def split_indices_by_region(dataset: E1ChipDataset, val_regions: set, test_regions: set) -> Tuple[list, list, list]:
    overlap = val_regions & test_regions
    if overlap:
        raise ValueError(f"Regiones repetidas en val y test: {sorted(overlap)}")

    known_regions = {record["region"] for record in dataset.records}
    unknown = (val_regions | test_regions) - known_regions
    if unknown:
        raise ValueError(f"Regiones no encontradas en manifest: {sorted(unknown)}")

    train_idx, val_idx, test_idx = [], [], []
    for idx, record in enumerate(dataset.records):
        region = record["region"]
        if region in val_regions:
            val_idx.append(idx)
        elif region in test_regions:
            test_idx.append(idx)
        else:
            train_idx.append(idx)

    if not train_idx:
        raise ValueError("Split por region dejo train vacio")
    if val_regions and not val_idx:
        raise ValueError("Split por region dejo val vacio")
    if test_regions and not test_idx:
        raise ValueError("Split por region dejo test vacio")
    return train_idx, val_idx, test_idx


def build_balanced_sampler(dataset: E1ChipDataset, indices: list, class_names: list) -> WeightedRandomSampler:
    targets = np.asarray([dataset.records[i]["target"] for i in indices], dtype=np.float32)
    dominant = targets.argmax(axis=1)
    counts = np.bincount(dominant, minlength=len(class_names)).astype(np.float64)
    weights = np.asarray([1.0 / max(counts[int(cls)], 1.0) for cls in dominant], dtype=np.float64)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(indices),
        replacement=True,
    )


def move_inputs(inputs: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in inputs.items()}


def run_epoch(
    model,
    loader,
    loss_fn,
    device: torch.device,
    optimizer=None,
) -> Tuple[float, Dict[str, float], torch.Tensor, torch.Tensor]:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_kl = 0.0
    total_rmse = 0.0
    total_items = 0
    last_pred = None
    last_target = None

    for inputs, targets, _records in loader:
        inputs = move_inputs(inputs, device)
        targets = targets.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            outputs = model(inputs)
            loss = loss_fn(outputs["probs"], targets)
            if train:
                loss.backward()
                optimizer.step()

        batch_size = targets.size(0)
        components = loss_fn.components(outputs["probs"].detach(), targets.detach())
        total_loss += float(loss.detach().item()) * batch_size
        total_kl += components["kl"] * batch_size
        total_rmse += components["rmse"] * batch_size
        total_items += batch_size
        last_pred = outputs["probs"].detach().cpu()
        last_target = targets.detach().cpu()

    mean_loss = total_loss / max(total_items, 1)
    components = {
        "kl": total_kl / max(total_items, 1),
        "rmse": total_rmse / max(total_items, 1),
    }
    return mean_loss, components, last_pred, last_target


def region_counts(dataset: E1ChipDataset, indices: list) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for idx in indices:
        region = dataset.records[idx]["region"]
        counts[region] = counts.get(region, 0) + 1
    return dict(sorted(counts.items()))


def format_distribution(values: Iterable[float], class_names: list) -> str:
    return ", ".join(f"{name}={float(value):.3f}" for name, value in zip(class_names, values))


def collect_predictions(model, loader, device: torch.device, num_classes: int) -> Tuple[torch.Tensor, torch.Tensor, list]:
    model.eval()
    preds = []
    targets_all = []
    regions = []
    for inputs, targets, _records in loader:
        inputs = move_inputs(inputs, device)
        with torch.no_grad():
            outputs = model(inputs)
        preds.append(outputs["probs"].detach().cpu())
        targets_all.append(targets.detach().cpu())
        regions.extend([record["region"] for record in _records])

    if not preds:
        return torch.empty((0, num_classes)), torch.empty((0, num_classes)), []
    return torch.cat(preds, dim=0), torch.cat(targets_all, dim=0), regions


def pearson_1d(preds: torch.Tensor, targets: torch.Tensor) -> Optional[float]:
    if preds.numel() < 2:
        return None
    pred_centered = preds - preds.mean()
    target_centered = targets - targets.mean()
    denom = torch.sqrt((pred_centered**2).sum() * (target_centered**2).sum())
    if float(denom.item()) <= 1e-12:
        return None
    return float(((pred_centered * target_centered).sum() / denom).item())


def proportion_metrics(preds: torch.Tensor, targets: torch.Tensor, class_names: list) -> Dict[str, object]:
    if preds.numel() == 0:
        return {}

    errors = preds - targets
    mae = errors.abs().mean(dim=0)
    rmse = torch.sqrt((errors**2).mean(dim=0))
    bias = errors.mean(dim=0)
    mean_pred = preds.mean(dim=0)
    mean_target = targets.mean(dim=0)
    pearson_values = [pearson_1d(preds[:, i], targets[:, i]) for i in range(len(class_names))]
    valid_pearson = [value for value in pearson_values if value is not None]

    return {
        "overall_mae": float(errors.abs().mean().item()),
        "overall_rmse": float(torch.sqrt((errors**2).mean()).item()),
        "overall_pearson": pearson_1d(preds.flatten(), targets.flatten()),
        "mae_by_class": {name: float(mae[i].item()) for i, name in enumerate(class_names)},
        "rmse_by_class": {name: float(rmse[i].item()) for i, name in enumerate(class_names)},
        "bias_by_class": {name: float(bias[i].item()) for i, name in enumerate(class_names)},
        "pearson_by_class": {name: pearson_values[i] for i, name in enumerate(class_names)},
        "mean_pearson_by_class": float(np.mean(valid_pearson)) if valid_pearson else None,
        "mean_pred": {name: float(mean_pred[i].item()) for i, name in enumerate(class_names)},
        "mean_target": {name: float(mean_target[i].item()) for i, name in enumerate(class_names)},
    }


def aggregate_by_region(
    preds: torch.Tensor,
    targets: torch.Tensor,
    regions: list,
    num_classes: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if preds.numel() == 0 or not regions:
        return torch.empty((0, num_classes)), torch.empty((0, num_classes))

    region_pred = []
    region_target = []
    regions_array = np.asarray(regions)
    for region in sorted(set(regions)):
        mask = torch.as_tensor(regions_array == region, dtype=torch.bool)
        region_pred.append(preds[mask].mean(dim=0))
        region_target.append(targets[mask].mean(dim=0))
    return torch.stack(region_pred, dim=0), torch.stack(region_target, dim=0)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = E1ChipDataset(args.manifest, root=PROJECT_ROOT, max_samples=args.max_samples)
    class_names = dataset.class_names
    val_regions = parse_region_list(args.val_regions)
    test_regions = parse_region_list(args.test_regions)
    if val_regions or test_regions:
        train_idx, val_idx, test_idx = split_indices_by_region(dataset, val_regions, test_regions)
        split_mode = "region"
    else:
        train_idx, val_idx = split_indices(len(dataset), args.val_fraction, args.seed)
        test_idx = []
        split_mode = "random"

    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx) if val_idx else None
    test_ds = Subset(dataset, test_idx) if test_idx else None
    train_sampler = build_balanced_sampler(dataset, train_idx, class_names) if args.balanced_sampler else None

    processor = load_processor(args.model_dir)
    collate = E1ProcessorCollate(processor)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate)
        if val_ds is not None
        else None
    )
    test_loader = (
        DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate)
        if test_ds is not None
        else None
    )

    model = E1DinoV3ProportionModel(
        model_dir=args.model_dir,
        num_classes=len(class_names),
        feature_mode=args.feature_mode,
        head_type=args.head_type,
        hidden_dim=args.hidden_dim,
        residual_blocks=args.residual_blocks,
        dropout=args.dropout,
        freeze_backbone=not args.unfreeze_backbone,
    ).to(device)
    loss_fn = KLRMSEProportionLoss(kl_weight=args.kl_weight, rmse_weight=args.rmse_weight)
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)

    config = {
        "manifest": str(args.manifest),
        "model_dir": str(args.model_dir),
        "feature_mode": args.feature_mode,
        "head_type": args.head_type,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "kl_weight": args.kl_weight,
        "rmse_weight": args.rmse_weight,
        "hidden_dim": args.hidden_dim,
        "residual_blocks": args.residual_blocks,
        "dropout": args.dropout,
        "max_samples": args.max_samples,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "device": str(device),
        "freeze_backbone": not args.unfreeze_backbone,
        "balanced_sampler": args.balanced_sampler,
        "split_mode": split_mode,
        "val_regions": sorted(val_regions),
        "test_regions": sorted(test_regions),
        "n_train": len(train_ds),
        "n_val": len(val_ds) if val_ds is not None else 0,
        "n_test": len(test_ds) if test_ds is not None else 0,
        "train_region_counts": region_counts(dataset, train_idx),
        "val_region_counts": region_counts(dataset, val_idx),
        "test_region_counts": region_counts(dataset, test_idx),
        "classes": class_names,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_val = float("inf")
    best_path = args.output_dir / "best_model.pt"
    last_path = args.output_dir / "last_model.pt"
    history_path = args.output_dir / "history.jsonl"
    if history_path.exists():
        history_path.unlink()

    print(f"device: {device}")
    print(
        f"samples: train={len(train_ds)} val={len(val_ds) if val_ds is not None else 0} "
        f"test={len(test_ds) if test_ds is not None else 0}"
    )
    print(f"split_mode: {split_mode}")
    print(f"train regions: {config['train_region_counts']}")
    if val_ds is not None:
        print(f"val regions: {config['val_region_counts']}")
    if test_ds is not None:
        print(f"test regions: {config['test_region_counts']}")
    print(f"feature_mode: {args.feature_mode} feature_dim={model.feature_dim}")
    print(f"head_type: {args.head_type} hidden_dim={args.hidden_dim} residual_blocks={args.residual_blocks}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_components, train_pred, train_target = run_epoch(
            model, train_loader, loss_fn, device, optimizer=optimizer
        )
        if val_loader is not None:
            with torch.no_grad():
                val_loss, val_components, val_pred, val_target = run_epoch(model, val_loader, loss_fn, device)
        else:
            val_loss, val_components, val_pred, val_target = train_loss, train_components, train_pred, train_target

        print(
            f"epoch {epoch:03d}/{args.epochs:03d} "
            f"train_loss={train_loss:.6f} train_kl={train_components['kl']:.6f} train_rmse={train_components['rmse']:.6f} "
            f"val_loss={val_loss:.6f} val_kl={val_components['kl']:.6f} val_rmse={val_components['rmse']:.6f}"
        )
        with history_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "train_kl": train_components["kl"],
                        "train_rmse": train_components["rmse"],
                        "val_loss": val_loss,
                        "val_kl": val_components["kl"],
                        "val_rmse": val_components["rmse"],
                    }
                )
                + "\n"
            )
        if val_pred is not None and epoch == args.epochs:
            print("last target:", format_distribution(val_target[0].tolist(), class_names))
            print("last pred:  ", format_distribution(val_pred[0].tolist(), class_names))

        state = {
            "model_state": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "val_loss": val_loss,
        }
        torch.save(state, last_path)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(state, best_path)

    print(f"best_val_loss: {best_val:.6f}")
    print(f"saved: {best_path}")

    if test_loader is not None:
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        with torch.no_grad():
            test_loss, test_components, test_pred, test_target = run_epoch(model, test_loader, loss_fn, device)
        all_test_pred, all_test_target, all_test_regions = collect_predictions(
            model,
            test_loader,
            device,
            len(class_names),
        )
        region_pred, region_target = aggregate_by_region(
            all_test_pred,
            all_test_target,
            all_test_regions,
            len(class_names),
        )
        test_metrics = {
            "test_loss": test_loss,
            "test_kl": test_components["kl"],
            "test_rmse": test_components["rmse"],
            "test_regions": sorted(test_regions),
            "n_test": len(test_ds),
        }
        test_metrics.update(proportion_metrics(all_test_pred, all_test_target, class_names))
        test_metrics["region_mean_metrics"] = proportion_metrics(region_pred, region_target, class_names)
        (args.output_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        print(
            f"test_loss={test_loss:.6f} test_kl={test_components['kl']:.6f} "
            f"test_rmse={test_components['rmse']:.6f}"
        )
        if test_metrics.get("mean_pearson_by_class") is not None:
            print(f"test_mean_pearson_by_class={test_metrics['mean_pearson_by_class']:.6f}")
        if test_pred is not None:
            print("test target:", format_distribution(test_target[0].tolist(), class_names))
            print("test pred:  ", format_distribution(test_pred[0].tolist(), class_names))


if __name__ == "__main__":
    main()
