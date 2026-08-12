"""Cache DINOv3 CLS/register tokens for every E2 chip.

This complements the spatial-token cache. It stores the non-spatial tokens from
the original DINO sequence:

    token 0      -> CLS
    tokens 1..R -> register tokens

The 196 patch tokens remain in extract_e2_token_features.py.
"""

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
from transformers import AutoModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.e2_features import sha256_file
from src.models.e1_vit import load_processor


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "e2" / "chips_e2_6class.jsonl"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "dinov3" / "dinov3-ViT-L14-tiny"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "e2"
    / "features"
    / "e2_6class_dinov3_vits14_special_tokens"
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


def prepare_output(output_dir: Path, overwrite: bool) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "special": output_dir / "special_tokens.npy",
        "pooler": output_dir / "pooler.npy",
        "metadata": output_dir / "metadata.json",
        "special_tmp": output_dir / "special_tokens.tmp.npy",
        "pooler_tmp": output_dir / "pooler.tmp.npy",
    }
    existing = [
        path
        for key, path in paths.items()
        if not key.endswith("_tmp") and path.exists()
    ]
    tmp_existing = [path for key, path in paths.items() if key.endswith("_tmp") and path.exists()]
    if (existing or tmp_existing) and not overwrite:
        names = ", ".join(path.name for path in existing + tmp_existing)
        raise FileExistsError(
            f"Ya existen {names} en {output_dir}; usa --overwrite para reemplazarlos"
        )
    if overwrite:
        for path in paths.values():
            path.unlink(missing_ok=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extrae CLS y register tokens DINOv3 de cada chip E2."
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

    paths = prepare_output(output_dir, args.overwrite)
    records = load_records(manifest)
    class_names = list(records[0]["target_names"])
    device = resolve_device(args.device)
    output_dtype = np.float16 if args.dtype == "float16" else np.float32

    by_naip_path: Dict[str, List[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_naip_path[record["naip_path"]].append(index)

    processor = load_processor(model_dir)
    model = AutoModel.from_pretrained(model_dir).to(device)
    model.eval()

    image_size = int(getattr(model.config, "image_size", 224))
    patch_size = int(getattr(model.config, "patch_size", 16))
    hidden_size = int(getattr(model.config, "hidden_size"))
    num_registers = int(getattr(model.config, "num_register_tokens", 0))
    special_count = 1 + num_registers
    token_names = ["cls"] + [f"register_{index}" for index in range(num_registers)]

    special_tokens = np.lib.format.open_memmap(
        paths["special_tmp"],
        mode="w+",
        dtype=output_dtype,
        shape=(len(records), special_count, hidden_size),
    )
    pooler = np.lib.format.open_memmap(
        paths["pooler_tmp"],
        mode="w+",
        dtype=output_dtype,
        shape=(len(records), hidden_size),
    )

    started = time.perf_counter()
    completed = 0
    minimum_special_norm = float("inf")
    minimum_pooler_norm = float("inf")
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
                        outputs = model(**inputs)

                    hidden = outputs.last_hidden_state[:, :special_count, :].float()
                    pooled = outputs.pooler_output.float()
                    if hidden.shape[1:] != (special_count, hidden_size):
                        raise RuntimeError(
                            f"Tokens especiales inesperados: {hidden.shape}"
                        )
                    if pooled.shape[1] != hidden_size:
                        raise RuntimeError(f"Pooler inesperado: {pooled.shape}")
                    if not torch.isfinite(hidden).all() or not torch.isfinite(pooled).all():
                        raise ValueError("CLS/registers o pooler contienen NaN o infinito")

                    special_norms = torch.linalg.vector_norm(hidden, dim=-1)
                    pooler_norms = torch.linalg.vector_norm(pooled, dim=-1)
                    minimum_special_norm = min(
                        minimum_special_norm,
                        float(special_norms.min().item()),
                    )
                    minimum_pooler_norm = min(
                        minimum_pooler_norm,
                        float(pooler_norms.min().item()),
                    )
                    maximum_abs = max(
                        maximum_abs,
                        float(hidden.abs().max().item()),
                        float(pooled.abs().max().item()),
                    )

                    special_tokens[batch_indices] = hidden.cpu().numpy().astype(
                        output_dtype,
                        copy=False,
                    )
                    pooler[batch_indices] = pooled.cpu().numpy().astype(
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

        special_tokens.flush()
        pooler.flush()
        if minimum_special_norm <= 0 or minimum_pooler_norm <= 0:
            raise ValueError("Se encontraron tokens especiales con norma cero")
    except Exception:
        del special_tokens
        del pooler
        paths["special_tmp"].unlink(missing_ok=True)
        paths["pooler_tmp"].unlink(missing_ok=True)
        raise

    elapsed_seconds = time.perf_counter() - started
    del special_tokens
    del pooler
    paths["special_tmp"].replace(paths["special"])
    paths["pooler_tmp"].replace(paths["pooler"])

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
        "feature_mode": "special_tokens",
        "special_token_file": paths["special"].name,
        "pooler_file": paths["pooler"].name,
        "dtype": args.dtype,
        "special_token_shape": [len(records), special_count, hidden_size],
        "pooler_shape": [len(records), hidden_size],
        "special_token_names": token_names,
        "sequence_layout": {
            "cls_index": 0,
            "register_indices": list(range(1, special_count)),
            "spatial_start_index": special_count,
        },
        "patch_size_pixels": patch_size,
        "image_size_pixels": image_size,
        "class_names": class_names,
        "regions": len(by_naip_path),
        "region_counts": dict(
            sorted(Counter(record["region"] for record in records).items())
        ),
        "batch_size": args.batch_size,
        "device": str(device),
        "minimum_special_norm_before_cast": minimum_special_norm,
        "minimum_pooler_norm_before_cast": minimum_pooler_norm,
        "maximum_abs_before_cast": maximum_abs,
        "elapsed_seconds": elapsed_seconds,
        "chips_per_second": len(records) / elapsed_seconds,
        "special_file_bytes": paths["special"].stat().st_size,
        "pooler_file_bytes": paths["pooler"].stat().st_size,
    }
    paths["metadata"].write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    print(f"special_tokens: {paths['special']}")
    print(f"pooler: {paths['pooler']}")
    print(f"metadata: {paths['metadata']}")
    print(f"special_shape: {metadata['special_token_shape']}")
    print(f"pooler_shape: {metadata['pooler_shape']}")
    print(
        "size_mib: "
        f"{(metadata['special_file_bytes'] + metadata['pooler_file_bytes']) / (1024 ** 2):.1f}"
    )
    print(f"elapsed_seconds: {elapsed_seconds:.2f}")
    print(f"chips_per_second: {metadata['chips_per_second']:.2f}")


if __name__ == "__main__":
    main()
