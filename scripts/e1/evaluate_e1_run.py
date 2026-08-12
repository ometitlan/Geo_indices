"""Evaluate a saved E1 run on its recorded split.

This is intentionally separate from training so old exploratory runs can be
re-scored after we add metrics such as Pearson correlation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.e1_chips import E1ChipDataset, E1ProcessorCollate
from src.models.e1_vit import E1DinoV3ProportionModel, load_processor
from src.training.e1_losses import KLRMSEProportionLoss

from train_e1_enhanced import (
    aggregate_by_region,
    collect_predictions,
    parse_region_list,
    proportion_metrics,
    resolve_device,
    run_epoch,
    split_indices,
    split_indices_by_region,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an E1 run checkpoint.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "e1" / "runs" / "e1_reference_78regions_5ep_region_split_balanced",
    )
    parser.add_argument("--checkpoint", default="best_model.pt")
    parser.add_argument("--output-name", default="test_metrics_full.json")
    parser.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_project_path(raw, default: Path) -> Path:
    if raw is None:
        return default
    path = Path(raw)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def infer_head_type(model_state: dict, config: dict) -> str:
    if config.get("head_type"):
        return str(config["head_type"])
    if any(key.startswith("head.input.") or key.startswith("head.blocks.") for key in model_state):
        return "residual"
    return "mlp"


def select_indices(dataset: E1ChipDataset, config: dict, split_name: str):
    val_regions = parse_region_list(",".join(config.get("val_regions", [])))
    test_regions = parse_region_list(",".join(config.get("test_regions", [])))

    if val_regions or test_regions:
        train_idx, val_idx, test_idx = split_indices_by_region(dataset, val_regions, test_regions)
    else:
        train_idx, val_idx = split_indices(len(dataset), float(config.get("val_fraction", 0.2)), int(config.get("seed", 42)))
        test_idx = []

    if split_name == "train":
        return train_idx
    if split_name == "val":
        return val_idx
    if split_name == "test":
        if test_idx:
            return test_idx
        raise ValueError("La corrida no tiene test_regions registrados; usa --split val/train/all.")
    return list(range(len(dataset)))


def main():
    args = parse_args()
    run_dir = args.run_dir.resolve()
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / args.checkpoint
    if not config_path.exists():
        raise FileNotFoundError(f"No encontre config.json en {run_dir}")
    if not checkpoint_path.exists():
        existing_metrics_path = run_dir / args.output_name
        if existing_metrics_path.exists():
            metrics = load_json(existing_metrics_path)
            print(f"checkpoint no encontrado: {checkpoint_path}")
            print(f"usando metricas guardadas: {existing_metrics_path}")
            print(
                f"split={metrics.get('split')} n={metrics.get('n')} "
                f"loss={float(metrics.get('loss', 0.0)):.6f}"
            )
            print(
                f"overall_mae={float(metrics.get('overall_mae', 0.0)):.6f} "
                f"overall_rmse={float(metrics.get('overall_rmse', 0.0)):.6f}"
            )
            if metrics.get("overall_pearson") is not None:
                print(f"overall_pearson={float(metrics['overall_pearson']):.6f}")
            region_metrics = metrics.get("region_mean_metrics") or {}
            if region_metrics.get("overall_pearson") is not None:
                print(f"region_mean_overall_pearson={float(region_metrics['overall_pearson']):.6f}")
            return
        raise FileNotFoundError(f"No encontre checkpoint: {checkpoint_path}")

    file_config = load_json(config_path)
    device = resolve_device(args.device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model_state = checkpoint["model_state"]
    checkpoint_config = checkpoint.get("config", {})
    config = {**file_config, **checkpoint_config}

    manifest = resolve_project_path(config.get("manifest"), PROJECT_ROOT / "data" / "processed" / "e1" / "chips.jsonl")
    model_dir = resolve_project_path(config.get("model_dir"), PROJECT_ROOT / "models" / "dinov3" / "dinov3-ViT-L14-tiny")
    dataset = E1ChipDataset(manifest, root=PROJECT_ROOT, max_samples=config.get("max_samples"))
    class_names = dataset.class_names
    indices = select_indices(dataset, config, args.split)
    batch_size = int(args.batch_size or config.get("batch_size", 8))

    processor = load_processor(model_dir)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=E1ProcessorCollate(processor),
    )

    head_type = infer_head_type(model_state, config)
    model = E1DinoV3ProportionModel(
        model_dir=model_dir,
        num_classes=len(class_names),
        feature_mode=config.get("feature_mode", "enhanced"),
        head_type=head_type,
        hidden_dim=int(config.get("hidden_dim", 256)),
        residual_blocks=int(config.get("residual_blocks", 2)),
        dropout=float(config.get("dropout", 0.2)),
        freeze_backbone=bool(config.get("freeze_backbone", True)),
    ).to(device)
    model.load_state_dict(model_state)

    loss_fn = KLRMSEProportionLoss(
        kl_weight=float(config.get("kl_weight", 0.5)),
        rmse_weight=float(config.get("rmse_weight", 0.5)),
    )

    with torch.no_grad():
        loss, components, _, _ = run_epoch(model, loader, loss_fn, device)
    preds, targets, regions = collect_predictions(model, loader, device, len(class_names))
    region_pred, region_target = aggregate_by_region(preds, targets, regions, len(class_names))

    metrics = {
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
        "checkpoint": args.checkpoint,
        "split": args.split,
        "n": len(indices),
        "loss": loss,
        "kl": components["kl"],
        "rmse_loss_component": components["rmse"],
        "classes": class_names,
    }
    metrics.update(proportion_metrics(preds, targets, class_names))
    metrics["region_mean_metrics"] = proportion_metrics(region_pred, region_target, class_names)

    output_path = run_dir / args.output_name
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"wrote: {output_path}")
    print(f"split={args.split} n={len(indices)} loss={loss:.6f}")
    print(f"overall_mae={metrics['overall_mae']:.6f} overall_rmse={metrics['overall_rmse']:.6f}")
    if metrics.get("overall_pearson") is not None:
        print(f"overall_pearson={metrics['overall_pearson']:.6f}")
    region_metrics = metrics.get("region_mean_metrics") or {}
    if region_metrics.get("overall_pearson") is not None:
        print(f"region_mean_overall_pearson={region_metrics['overall_pearson']:.6f}")


if __name__ == "__main__":
    main()
