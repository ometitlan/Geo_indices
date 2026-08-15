"""Evaluate a DINOv3 last-block E2 checkpoint from an existing run.

Use this when training was interrupted before the script wrote final metrics.
It rebuilds the dataset/model from run config.json, loads best.pt or last.pt,
and exports the same metrics, predictions, and figures as the training script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.evaluation.e2_reports import save_metrics, write_experiment_summary  # noqa: E402
from src.models.dinov3 import load_processor  # noqa: E402
from src.training.e2_losses import JensenShannonRMSEProportionLoss  # noqa: E402
from train_e2_dinov3_last_block import (  # noqa: E402
    E2DinoV3LastBlockProportionModel,
    E2NaipChipDataset,
    create_loaders,
    evaluate_and_export,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalua best.pt o last.pt de un run DINOv3 last-block."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", choices=["best", "last"], default="last")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--raster-cache-size", type=int, default=32)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-amp", action="store_true")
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


def filtered_model_config(raw_config: dict) -> dict:
    allowed = {
        "model_dir",
        "num_classes",
        "attention_hidden_dim",
        "head_hidden_dim",
        "dropout",
        "unfreeze_last_blocks",
        "unfreeze_final_norm",
    }
    config = {key: raw_config[key] for key in allowed if key in raw_config}
    config["model_dir"] = Path(config["model_dir"])
    return config


def main() -> None:
    args = parse_args()
    run_dir = resolve_path(args.run_dir)
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "checkpoints" / f"{args.checkpoint}.pt"
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = choose_device(args.device)
    amp_enabled = device.type == "cuda" and not args.no_amp

    manifest_path = Path(config["paths"]["manifest"])
    split_config_path = Path(config["paths"]["split_config"])
    split_config = json.loads(split_config_path.read_text(encoding="utf-8"))
    model_config = filtered_model_config(config["model"])
    processor = load_processor(model_config["model_dir"])
    dataset = E2NaipChipDataset(
        manifest_path=manifest_path,
        raster_cache_size=args.raster_cache_size,
    )
    train_indices, validation_indices, test_indices = dataset.split_indices(
        split_config["validation_regions"],
        split_config["test_regions"],
    )
    _, validation_loader, test_loader = create_loaders(
        dataset,
        processor,
        train_indices,
        validation_indices,
        test_indices,
        args.batch_size,
        args.num_workers,
        balanced_sampler=False,
        seed=int(config.get("seed", 42)),
        pin_memory=device.type == "cuda",
    )

    model = E2DinoV3LastBlockProportionModel(**model_config).to(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    loss_config = config.get("loss", {})
    loss_function = JensenShannonRMSEProportionLoss(
        js_weight=float(loss_config.get("js_weight", 0.7)),
        rmse_weight=float(loss_config.get("rmse_weight", 0.3)),
    )
    directories = {
        "metrics": run_dir / "metrics",
        "predictions": run_dir / "predictions",
        "figures": run_dir / "figures",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    split_suffix = "" if args.checkpoint == "best" else f"_{args.checkpoint}"
    special_token_names = ["cls"] + [
        f"register_{index}" for index in range(model.num_registers)
    ]
    token_grid = [model.grid_size, model.grid_size]
    validation_metrics = evaluate_and_export(
        f"validation{split_suffix}",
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
            f"test{split_suffix}",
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
        "manual_evaluation": True,
        "run_dir": str(run_dir),
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint["epoch"],
        "best_epoch_in_checkpoint": checkpoint.get("best_epoch"),
        "best_validation_mae_in_checkpoint": checkpoint.get("best_validation_mae"),
        "validation": validation_metrics["overall"],
        "validation_attention": validation_metrics["attention"],
        "test": test_metrics["overall"] if test_metrics is not None else None,
        "test_attention": (
            test_metrics["attention"] if test_metrics is not None else None
        ),
    }
    save_metrics(summary, run_dir / "metrics" / f"manual_{args.checkpoint}_summary.json")
    write_experiment_summary(
        run_dir / f"SUMMARY_manual_{args.checkpoint}.md",
        config["experiment_name"],
        int(checkpoint.get("best_epoch", checkpoint["epoch"])),
        validation_metrics,
        test_metrics,
        dataset.class_names,
        "omitido por --skip-test" if args.skip_test else "test exploratorio calculado",
    )
    print(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "checkpoint_epoch": checkpoint["epoch"],
                "validation_mae": validation_metrics["overall"]["mae"],
                "test_mae": (
                    test_metrics["overall"]["mae"]
                    if test_metrics is not None
                    else None
                ),
                "summary": str(run_dir / f"SUMMARY_manual_{args.checkpoint}.md"),
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    dataset.close()


if __name__ == "__main__":
    main()
