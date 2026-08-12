"""Extract frozen DINOv3 features for every chip in an E2 manifest.

Rows in features.npy preserve the exact JSONL manifest order. Raster reads are
grouped by NAIP file so each regional GeoTIFF is opened only once.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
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

from src.models.e1_vit import E1DinoV3ProportionModel, load_processor


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "e2" / "chips_e2_6class.jsonl"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "dinov3" / "dinov3-ViT-L14-tiny"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "e2"
    / "features"
    / "e2_6class_dinov3_vitl14_enhanced"
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


def prepare_output(output_dir: Path, overwrite: bool) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "features.npy"
    metadata_path = output_dir / "metadata.json"
    existing = [path for path in (features_path, metadata_path) if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Ya existen {names} en {output_dir}; usa --overwrite para reemplazarlos"
        )
    if overwrite:
        for path in (features_path, metadata_path, output_dir / "features.tmp.npy"):
            path.unlink(missing_ok=True)
    return features_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen DINOv3 features for E2 chips.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--feature-mode", choices=["simple", "enhanced"], default="enhanced")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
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

    features_path, metadata_path = prepare_output(output_dir, args.overwrite)
    temporary_features_path = output_dir / "features.tmp.npy"
    records = load_records(manifest)
    class_names = list(records[0]["target_names"])
    device = resolve_device(args.device)

    by_naip_path: Dict[str, List[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_naip_path[record["naip_path"]].append(index)

    processor = load_processor(model_dir)
    model = E1DinoV3ProportionModel(
        model_dir=model_dir,
        num_classes=len(class_names),
        feature_mode=args.feature_mode,
        freeze_backbone=True,
    ).to(device)
    model.eval()

    feature_dim = int(model.feature_dim)
    features = np.lib.format.open_memmap(
        temporary_features_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(records), feature_dim),
    )

    started = time.perf_counter()
    completed = 0
    try:
        for region_number, relative_path in enumerate(sorted(by_naip_path), start=1):
            indices = by_naip_path[relative_path]
            naip_path = PROJECT_ROOT / relative_path
            if not naip_path.exists():
                raise FileNotFoundError(naip_path)

            with rasterio.open(naip_path) as src:
                for batch_indices in iter_batches(indices, args.batch_size):
                    images = [read_chip(src, records[index]) for index in batch_indices]
                    inputs = processor(images=images, return_tensors="pt")
                    inputs = {
                        key: value.to(device, non_blocking=True)
                        for key, value in inputs.items()
                    }
                    with torch.inference_mode():
                        batch_features = model.extract_features(inputs)
                    features[batch_indices] = batch_features.float().cpu().numpy()
                    completed += len(batch_indices)

            elapsed = time.perf_counter() - started
            rate = completed / elapsed if elapsed > 0 else 0.0
            print(
                f"[{region_number:02d}/{len(by_naip_path):02d}] "
                f"{Path(relative_path).parent.name}: {len(indices)} chips, "
                f"total={completed}/{len(records)}, {rate:.1f} chips/s",
                flush=True,
            )

        features.flush()
        if not np.isfinite(features).all():
            raise ValueError("La matriz de features contiene NaN o infinito")
        feature_norms = np.linalg.norm(features, axis=1)
        if float(feature_norms.min()) <= 0:
            raise ValueError("La matriz contiene features con norma cero")
    except Exception:
        del features
        temporary_features_path.unlink(missing_ok=True)
        raise

    elapsed_seconds = time.perf_counter() - started
    del features
    temporary_features_path.replace(features_path)

    model_weights = model_dir / "model.safetensors"
    metadata = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "row_order": "JSONL manifest line order",
        "model_dir": str(model_dir),
        "model_weights_sha256": sha256_file(model_weights) if model_weights.exists() else None,
        "feature_mode": args.feature_mode,
        "feature_file": features_path.name,
        "feature_dtype": "float32",
        "feature_shape": [len(records), feature_dim],
        "class_names": class_names,
        "regions": len(by_naip_path),
        "region_counts": dict(sorted(Counter(record["region"] for record in records).items())),
        "batch_size": args.batch_size,
        "device": str(device),
        "elapsed_seconds": elapsed_seconds,
        "chips_per_second": len(records) / elapsed_seconds,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"features: {features_path}")
    print(f"metadata: {metadata_path}")
    print(f"shape: {metadata['feature_shape']}")
    print(f"elapsed_seconds: {elapsed_seconds:.2f}")
    print(f"chips_per_second: {metadata['chips_per_second']:.2f}")


if __name__ == "__main__":
    main()
