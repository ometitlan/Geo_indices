"""Build the E1 chip manifest from local NAIP/NLCD GeoTIFF pairs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.e1_chips import write_manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Build E1 NAIP chip manifest with NLCD proportion targets.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "processed" / "e1" / "chips.jsonl")
    parser.add_argument("--chip-size", type=int, default=224)
    parser.add_argument("--stride", type=int, default=224)
    parser.add_argument("--min-valid-ratio", type=float, default=0.8)
    parser.add_argument("--max-chips-per-region", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    summary = write_manifest(
        raw_dir=args.raw_dir,
        output_path=args.output,
        root=PROJECT_ROOT,
        chip_size=args.chip_size,
        stride=args.stride,
        min_valid_ratio=args.min_valid_ratio,
        max_chips_per_region=args.max_chips_per_region,
    )
    print(f"manifest: {args.output}")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
