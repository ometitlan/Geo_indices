"""Cache contextualized DINOv3 spatial tokens for every E2 chip."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.e2_features import sha256_file
from src.models.e1_vit import E1DinoV3ProportionModel, load_processor


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "e2" / "chips_e2_6class.jsonl"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "dinov3" / "dinov3-ViT-L14-tiny"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "e2"
    / "features"
    / "e2_6class_dinov3_vits14_tokens"
)


def load_records(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if raw == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicito CUDA pero no esta disponible")
    return torch.device(raw)


def iter_batches(values: List[int], batch_size: int) -> Iterable[List[int]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def read_chip(src, record: Dict) -> Image.Image:
    size = int(record["chip_size"])
    chip = src.read(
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


def prepare_output(output_dir: Path, overwrite: bool) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = output_dir / "tokens.npy"
    metadata_path = output_dir / "metadata.json"
    temporary_path = output_dir / "tokens.tmp.npy"
    existing = [path for path in (tokens_path, metadata_path, temporary_path) if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Ya existen {names} en {output_dir}; usa --overwrite para reemplazarlos"
        )
    if overwrite:
        for path in (tokens_path, metadata_path, temporary_path):
            path.unlink(missing_ok=True)
    return tokens_path, metadata_path, temporary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extrae los 196 tokens espaciales DINOv3 de cada chip E2."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = args.manifest.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if args.batch_size < 1:
        raise ValueError("--batch-size debe ser >= 1")
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    if not model_dir.exists():
        raise FileNotFoundError(model_dir)

    tokens_path, metadata_path, temporary_path = prepare_output(
        output_dir,
        args.overwrite,
    )
    records = load_records(manifest)
    class_names = list(records[0]["target_names"])
    device = resolve_device(args.device)
    output_dtype = np.float16 if args.dtype == "float16" else np.float32

    by_naip_path: Dict[str, List[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_naip_path[record["naip_path"]].append(index)

    processor = load_processor(model_dir)
    model = E1DinoV3ProportionModel(
        model_dir=model_dir,
        num_classes=len(class_names),
        freeze_backbone=True,
    ).to(device)
    model.eval()

    image_size = int(model.backbone.config.image_size)
    patch_size = int(model.backbone.config.patch_size)
    grid_size = image_size // patch_size
    token_count = grid_size * grid_size
    token_dim = int(model.backbone.config.hidden_size)
    tokens = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=output_dtype,
        shape=(len(records), token_count, token_dim),
    )

    started = time.perf_counter()
    completed = 0
    minimum_norm = float("inf")
    maximum_abs = 0.0
    try:
        for region_number, relative_path in enumerate(sorted(by_naip_path), start=1):
            indices = by_naip_path[relative_path]
            naip_path = PROJECT_ROOT / relative_path
            if not naip_path.exists():
                raise FileNotFoundError(naip_path)

            with rasterio.open(naip_path) as source:
                for batch_indices in iter_batches(indices, args.batch_size):
                    images = [read_chip(source, records[index]) for index in batch_indices]
                    inputs = processor(images=images, return_tensors="pt")
                    inputs = {
                        key: value.to(device, non_blocking=True)
                        for key, value in inputs.items()
                    }
                    with torch.inference_mode():
                        batch_tokens, token_grid = model.extract_spatial_tokens(inputs)
                    if token_grid != (grid_size, grid_size):
                        raise RuntimeError(
                            f"Grid inesperado: {token_grid} != {(grid_size, grid_size)}"
                        )
                    batch_tokens = batch_tokens.float()
                    if not torch.isfinite(batch_tokens).all():
                        raise ValueError("Los tokens contienen NaN o infinito")
                    norms = torch.linalg.vector_norm(batch_tokens, dim=-1)
                    minimum_norm = min(minimum_norm, float(norms.min().item()))
                    maximum_abs = max(maximum_abs, float(batch_tokens.abs().max().item()))
                    tokens[batch_indices] = batch_tokens.cpu().numpy().astype(
                        output_dtype,
                        copy=False,
                    )
                    completed += len(batch_indices)

            elapsed = time.perf_counter() - started
            rate = completed / elapsed if elapsed > 0 else 0.0
            print(
                f"[{region_number:02d}/{len(by_naip_path):02d}] "
                f"{Path(relative_path).parent.name}: {len(indices)} chips, "
                f"total={completed}/{len(records)}, {rate:.1f} chips/s",
                flush=True,
            )

        tokens.flush()
        if minimum_norm <= 0:
            raise ValueError("Se encontraron tokens con norma cero")
    except Exception:
        del tokens
        temporary_path.unlink(missing_ok=True)
        raise

    elapsed_seconds = time.perf_counter() - started
    del tokens
    temporary_path.replace(tokens_path)

    model_weights = model_dir / "model.safetensors"
    metadata = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "row_order": "JSONL manifest line order",
        "model_dir": str(model_dir),
        "model_weights_sha256": (
            sha256_file(model_weights) if model_weights.exists() else None
        ),
        "feature_mode": "spatial_tokens",
        "token_file": tokens_path.name,
        "token_dtype": args.dtype,
        "token_shape": [len(records), token_count, token_dim],
        "token_grid": [grid_size, grid_size],
        "patch_size_pixels": patch_size,
        "image_size_pixels": image_size,
        "context": "Each token is contextualized by DINOv3 self-attention.",
        "class_names": class_names,
        "regions": len(by_naip_path),
        "region_counts": dict(
            sorted(Counter(record["region"] for record in records).items())
        ),
        "batch_size": args.batch_size,
        "device": str(device),
        "minimum_token_norm_before_cast": minimum_norm,
        "maximum_abs_before_cast": maximum_abs,
        "elapsed_seconds": elapsed_seconds,
        "chips_per_second": len(records) / elapsed_seconds,
        "file_bytes": tokens_path.stat().st_size,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    print(f"tokens: {tokens_path}")
    print(f"metadata: {metadata_path}")
    print(f"shape: {metadata['token_shape']}")
    print(f"size_gib: {metadata['file_bytes'] / (1024 ** 3):.2f}")
    print(f"elapsed_seconds: {elapsed_seconds:.2f}")
    print(f"chips_per_second: {metadata['chips_per_second']:.2f}")


if __name__ == "__main__":
    main()
