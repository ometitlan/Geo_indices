"""Extract frozen DINOv3 pooler embeddings from downloaded E4 JPEG chips."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List

import numpy as np
from PIL import Image
import torch
from transformers import AutoModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.dinov3 import load_processor


DEFAULT_MANIFEST = PROJECT_ROOT / "data/processed/e4_smoke/naip_trial/chips.jsonl"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models/dinov3/dinov3-ViT-L14-tiny"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "data/processed/e4_smoke/naip_trial/features/dinov3_pooler"
)


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"JSONL vacio: {path}")
    return rows


def batches(rows: List[Dict], batch_size: int) -> Iterable[List[Dict]]:
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def device_from_name(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA no esta disponible")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrae pooler DINOv3 para chips E4 JPEG.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("batch-size debe ser >= 1")
    manifest = resolve(args.manifest)
    model_dir = resolve(args.model_dir)
    output_dir = resolve(args.output_dir)
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    if not model_dir.exists():
        raise FileNotFoundError(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / "features.npy"
    metadata_path = output_dir / "metadata.json"
    temporary_path = output_dir / "features.tmp.npy"
    if any(path.exists() for path in (feature_path, metadata_path, temporary_path)):
        if not args.overwrite:
            raise FileExistsError(f"Ya existe el cache en {output_dir}; usa --overwrite")
        for path in (feature_path, metadata_path, temporary_path):
            path.unlink(missing_ok=True)

    rows = load_jsonl(manifest)
    for row in rows:
        path = resolve(Path(row["image_path"]))
        if not path.exists():
            raise FileNotFoundError(path)

    device = device_from_name(args.device)
    processor = load_processor(model_dir)
    model = AutoModel.from_pretrained(model_dir).to(device)
    model.eval()
    hidden_size = int(model.config.hidden_size)
    output_dtype = np.float16 if args.dtype == "float16" else np.float32
    features = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=output_dtype,
        shape=(len(rows), hidden_size),
    )

    started = time.perf_counter()
    completed = 0
    minimum_norm = float("inf")
    try:
        for batch_number, batch in enumerate(batches(rows, args.batch_size), start=1):
            images = []
            for row in batch:
                with Image.open(resolve(Path(row["image_path"]))) as image:
                    images.append(image.convert("RGB").copy())
            inputs = processor(images=images, return_tensors="pt")
            inputs = {
                key: value.to(device, non_blocking=True) for key, value in inputs.items()
            }
            with torch.inference_mode():
                pooled = model(**inputs).pooler_output.float()
            if not torch.isfinite(pooled).all():
                raise ValueError("El pooler contiene NaN o infinito")
            norms = torch.linalg.vector_norm(pooled, dim=1)
            minimum_norm = min(minimum_norm, float(norms.min().item()))
            start = completed
            completed += len(batch)
            features[start:completed] = pooled.cpu().numpy().astype(output_dtype, copy=False)
            if batch_number % 25 == 0 or completed == len(rows):
                elapsed = time.perf_counter() - started
                print(
                    f"chips={completed}/{len(rows)}; rate={completed/elapsed:.1f}/s",
                    flush=True,
                )
        features.flush()
        if minimum_norm <= 0:
            raise ValueError("Se encontraron embeddings con norma cero")
    except Exception:
        del features
        temporary_path.unlink(missing_ok=True)
        raise
    del features
    temporary_path.replace(feature_path)
    elapsed = time.perf_counter() - started
    weights = model_dir / "model.safetensors"
    metadata = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "row_order": "E4 JSONL manifest line order",
        "e4_manifest": manifest.relative_to(PROJECT_ROOT).as_posix(),
        "e4_manifest_sha256": sha256_file(manifest),
        "source_model_dir": model_dir.relative_to(PROJECT_ROOT).as_posix(),
        "source_model_weights_sha256": sha256_file(weights) if weights.exists() else None,
        "source_feature_mode": "pooler_output",
        "feature_file": feature_path.name,
        "feature_dtype": np.dtype(output_dtype).name,
        "feature_shape": [len(rows), hidden_size],
        "batch_size": args.batch_size,
        "device": str(device),
        "minimum_embedding_norm_before_cast": minimum_norm,
        "elapsed_seconds": elapsed,
        "chips_per_second": len(rows) / elapsed,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
