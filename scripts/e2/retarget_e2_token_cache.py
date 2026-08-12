"""Reuse one E2 token cache for a manifest with identical image rows."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.e2_features import sha256_file


DEFAULT_SOURCE_MANIFEST = (
    PROJECT_ROOT / "data" / "processed" / "e2" / "chips_e2_6class.jsonl"
)
DEFAULT_TARGET_MANIFEST = (
    PROJECT_ROOT / "data" / "processed" / "e2" / "chips_e2_8class_barren3.jsonl"
)
DEFAULT_SOURCE_CACHE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "e2"
    / "features"
    / "e2_6class_dinov3_vits14_tokens"
)
DEFAULT_OUTPUT_CACHE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "e2"
    / "features"
    / "e2_8class_barren3_dinov3_vits14_tokens"
)
IDENTITY_FIELDS = ("sample_id", "region", "naip_path", "row", "col", "chip_size")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Crea metadata para una taxonomia nueva y reutiliza tokens.npy "
            "cuando las filas de imagen son identicas."
        )
    )
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--target-manifest", type=Path, default=DEFAULT_TARGET_MANIFEST)
    parser.add_argument("--source-cache", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--output-cache", type=Path, default=DEFAULT_OUTPUT_CACHE)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_records(path: Path) -> List[Dict]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def validate_row_identity(source: List[Dict], target: List[Dict]) -> None:
    if len(source) != len(target):
        raise ValueError(f"Numero de filas distinto: {len(source)} != {len(target)}")
    for index, (source_row, target_row) in enumerate(zip(source, target)):
        for field in IDENTITY_FIELDS:
            if source_row[field] != target_row[field]:
                raise ValueError(
                    f"Fila {index} cambia {field}: "
                    f"{source_row[field]} != {target_row[field]}"
                )


def create_shared_file(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def main() -> None:
    args = parse_args()
    source_manifest = args.source_manifest.expanduser().resolve()
    target_manifest = args.target_manifest.expanduser().resolve()
    source_cache = args.source_cache.expanduser().resolve()
    output_cache = args.output_cache.expanduser().resolve()
    source_metadata_path = source_cache / "metadata.json"

    for path in (source_manifest, target_manifest, source_metadata_path):
        if not path.exists():
            raise FileNotFoundError(path)
    source_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
    token_name = source_metadata.get("token_file", "tokens.npy")
    source_tokens = source_cache / token_name
    if not source_tokens.exists():
        raise FileNotFoundError(source_tokens)

    source_records = load_records(source_manifest)
    target_records = load_records(target_manifest)
    validate_row_identity(source_records, target_records)
    class_names = list(target_records[0]["target_names"])

    output_cache.mkdir(parents=True, exist_ok=True)
    target_tokens = output_cache / token_name
    target_metadata = output_cache / "metadata.json"
    existing = [path for path in (target_tokens, target_metadata) if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"El cache destino ya existe: {output_cache}. Usa --overwrite."
        )
    for path in existing:
        path.unlink()

    reuse_method = create_shared_file(source_tokens, target_tokens)
    metadata = dict(source_metadata)
    metadata.update(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "manifest": str(target_manifest),
            "manifest_sha256": sha256_file(target_manifest),
            "class_names": class_names,
            "retargeted_from": str(source_cache),
            "source_manifest": str(source_manifest),
            "token_reuse_method": reuse_method,
            "token_content_recomputed": False,
        }
    )
    target_metadata.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"cache: {output_cache}")
    print(f"rows validated: {len(target_records)}")
    print(f"classes: {', '.join(class_names)}")
    print(f"token reuse: {reuse_method}")
    print(f"tokens recomputed: false")


if __name__ == "__main__":
    main()
