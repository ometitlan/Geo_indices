"""E1 chip manifest and dataset utilities.

E1 treats one NAIP chip as one training sample. The target is the
area-weighted NLCD class distribution over the chip footprint.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image
from rasterio.coords import BoundingBox
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset


CLASS_NAMES = ["vegetation", "soil", "water", "urban"]
NUM_CLASSES = len(CLASS_NAMES)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def chip_bounds(src, row: int, col: int, size: int) -> Tuple[float, float, float, float]:
    x0, y0 = src.transform * (col, row)
    x1, y1 = src.transform * (col + size, row + size)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def bounds_area(bounds: BoundingBox) -> float:
    return max(0.0, bounds.right - bounds.left) * max(0.0, bounds.top - bounds.bottom)


def bounds_intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    left = max(a.left, b.left)
    right = min(a.right, b.right)
    bottom = max(a.bottom, b.bottom)
    top = min(a.top, b.top)
    return max(0.0, right - left) * max(0.0, top - bottom)


def verify_raster_pair(naip_path: Path, nlcd_path: Path, min_overlap: float = 0.95) -> Dict[str, float]:
    """Check CRS and footprint overlap for a NAIP/NLCD pair."""
    with rasterio.open(naip_path) as naip_src, rasterio.open(nlcd_path) as nlcd_src:
        if naip_src.crs != nlcd_src.crs:
            raise ValueError(f"CRS distinto para {naip_path} y {nlcd_path}: {naip_src.crs} vs {nlcd_src.crs}")

        intersection = bounds_intersection_area(naip_src.bounds, nlcd_src.bounds)
        naip_area = bounds_area(naip_src.bounds)
        nlcd_area = bounds_area(nlcd_src.bounds)
        naip_overlap = intersection / naip_area if naip_area > 0 else 0.0
        nlcd_overlap = intersection / nlcd_area if nlcd_area > 0 else 0.0

    if naip_overlap < min_overlap or nlcd_overlap < min_overlap:
        raise ValueError(
            "NAIP/NLCD no se empalman suficiente: "
            f"naip_overlap={naip_overlap:.3f}, nlcd_overlap={nlcd_overlap:.3f}"
        )

    return {
        "intersection_area": float(intersection),
        "naip_overlap": float(naip_overlap),
        "nlcd_overlap": float(nlcd_overlap),
    }


def weighted_nlcd_proportions(
    nlcd_src,
    chip_bounds_xy: Tuple[float, float, float, float],
) -> Tuple[np.ndarray, float, Tuple[int, int, int, int]]:
    """Compute area-weighted NLCD proportions for one chip footprint.

    NLCD values are expected to already be remapped to:
        0 vegetation, 1 soil, 2 water, 3 urban, 255 ignored.
    """
    xmin, ymin, xmax, ymax = chip_bounds_xy
    tf = nlcd_src.transform
    res_x = abs(tf.a)
    res_y = abs(tf.e)
    chip_area = max(0.0, xmax - xmin) * max(0.0, ymax - ymin)

    row_top, col_left = nlcd_src.index(xmin, ymax)
    row_bot, col_right = nlcd_src.index(xmax, ymin)
    r0 = max(0, min(row_top, row_bot))
    r1 = min(nlcd_src.height, max(row_top, row_bot) + 1)
    c0 = max(0, min(col_left, col_right))
    c1 = min(nlcd_src.width, max(col_left, col_right) + 1)

    if r0 >= r1 or c0 >= c1:
        return np.zeros(NUM_CLASSES, dtype=np.float32), 0.0, (r0, r1, c0, c1)

    window = Window(c0, r0, c1 - c0, r1 - r0)
    nlcd = nlcd_src.read(1, window=window)
    area_by_class = np.zeros(NUM_CLASSES, dtype=np.float64)
    valid_area = 0.0

    for rr in range(r0, r1):
        for cc in range(c0, c1):
            cls = int(nlcd[rr - r0, cc - c0])
            if cls < 0 or cls >= NUM_CLASSES:
                continue

            px_xmin = tf.c + cc * tf.a
            px_xmax = px_xmin + res_x
            px_ymax = tf.f + rr * tf.e
            px_ymin = px_ymax - res_y

            ix_min = max(xmin, min(px_xmin, px_xmax))
            ix_max = min(xmax, max(px_xmin, px_xmax))
            iy_min = max(ymin, min(px_ymin, px_ymax))
            iy_max = min(ymax, max(px_ymin, px_ymax))

            if ix_max <= ix_min or iy_max <= iy_min:
                continue

            area = (ix_max - ix_min) * (iy_max - iy_min)
            area_by_class[cls] += area
            valid_area += area

    if valid_area <= 0 or chip_area <= 0:
        return np.zeros(NUM_CLASSES, dtype=np.float32), 0.0, (r0, r1, c0, c1)

    return (area_by_class / valid_area).astype(np.float32), float(valid_area / chip_area), (r0, r1, c0, c1)


def iter_region_chip_records(
    region: str,
    naip_path: Path,
    nlcd_path: Path,
    root: Path,
    chip_size: int = 224,
    stride: int = 224,
    min_valid_ratio: float = 0.8,
    max_chips: Optional[int] = None,
) -> Iterable[Dict]:
    """Yield manifest records for all valid chips in one region."""
    pair_check = verify_raster_pair(naip_path, nlcd_path)
    emitted = 0

    with rasterio.open(naip_path) as naip_src, rasterio.open(nlcd_path) as nlcd_src:
        if naip_src.count < 3:
            raise ValueError(f"NAIP necesita al menos 3 bandas RGB: {naip_path}")

        for row in range(0, naip_src.height - chip_size + 1, stride):
            for col in range(0, naip_src.width - chip_size + 1, stride):
                bounds = chip_bounds(naip_src, row, col, chip_size)
                target, valid_ratio, nlcd_window = weighted_nlcd_proportions(nlcd_src, bounds)
                if valid_ratio < min_valid_ratio:
                    continue

                record = {
                    "sample_id": f"{region}_r{row}_c{col}",
                    "region": region,
                    "naip_path": str(naip_path.resolve().relative_to(root.resolve())),
                    "nlcd_path": str(nlcd_path.resolve().relative_to(root.resolve())),
                    "row": int(row),
                    "col": int(col),
                    "chip_size": int(chip_size),
                    "stride": int(stride),
                    "bounds": [float(v) for v in bounds],
                    "target": [float(v) for v in target],
                    "target_names": CLASS_NAMES,
                    "valid_ratio": float(valid_ratio),
                    "nlcd_window_rc": [int(v) for v in nlcd_window],
                    "pair_overlap": pair_check,
                }
                yield record
                emitted += 1
                if max_chips is not None and emitted >= max_chips:
                    return


def find_e0_regions(raw_dir: Path) -> List[Tuple[str, Path, Path]]:
    e0_dir = raw_dir / "e0"
    regions: List[Tuple[str, Path, Path]] = []
    if not e0_dir.exists():
        return regions

    for region_dir in sorted(e0_dir.iterdir()):
        if not region_dir.is_dir():
            continue
        naip_path = region_dir / "naip.tif"
        nlcd_path = region_dir / "nlcd.tif"
        if naip_path.exists() and nlcd_path.exists():
            regions.append((region_dir.name, naip_path, nlcd_path))
    return regions


def write_manifest(
    raw_dir: Path,
    output_path: Path,
    root: Optional[Path] = None,
    chip_size: int = 224,
    stride: int = 224,
    min_valid_ratio: float = 0.8,
    max_chips_per_region: Optional[int] = None,
) -> Dict[str, int]:
    root = project_root() if root is None else root
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    per_region: Dict[str, int] = {}
    regions = find_e0_regions(raw_dir)
    if not regions:
        raise FileNotFoundError(f"No encontre pares data/raw/e0/<region>/naip.tif y nlcd.tif en {raw_dir}")

    with output_path.open("w", encoding="utf-8") as f:
        for region, naip_path, nlcd_path in regions:
            count = 0
            for record in iter_region_chip_records(
                region=region,
                naip_path=naip_path,
                nlcd_path=nlcd_path,
                root=root,
                chip_size=chip_size,
                stride=stride,
                min_valid_ratio=min_valid_ratio,
                max_chips=max_chips_per_region,
            ):
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                total += 1
            per_region[region] = count

    return {"total": total, **{f"region_{k}": v for k, v in per_region.items()}}


class E1ChipDataset(Dataset):
    """PyTorch dataset that reads NAIP chips lazily from a JSONL manifest."""

    def __init__(self, manifest_path: Path, root: Optional[Path] = None, max_samples: Optional[int] = None):
        self.manifest_path = Path(manifest_path)
        self.root = project_root() if root is None else Path(root)
        self.records = self._load_records(max_samples=max_samples)
        if not self.records:
            raise ValueError(f"Manifest vacio: {self.manifest_path}")
        self.class_names = list(self.records[0].get("target_names", CLASS_NAMES))
        self.num_classes = len(self.class_names)
        for record in self.records:
            target = record.get("target", [])
            if len(target) != self.num_classes:
                raise ValueError(
                    f"Target con longitud inesperada en {record.get('sample_id')}: "
                    f"{len(target)} != {self.num_classes}"
                )

    def _load_records(self, max_samples: Optional[int]) -> List[Dict]:
        records: List[Dict] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
                if max_samples is not None and len(records) >= max_samples:
                    break
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        naip_path = self.root / record["naip_path"]
        row = int(record["row"])
        col = int(record["col"])
        size = int(record["chip_size"])

        with rasterio.open(naip_path) as src:
            chip = src.read([1, 2, 3], window=Window(col, row, size, size))

        arr = np.moveaxis(chip, 0, -1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr, mode="RGB")
        target = torch.tensor(record["target"], dtype=torch.float32)
        return image, target, record


class E1ProcessorCollate:
    """Collate PIL chips with a Hugging Face image processor."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        images, targets, records = zip(*batch)
        inputs = self.processor(images=list(images), return_tensors="pt")
        return inputs, torch.stack(list(targets)), list(records)
