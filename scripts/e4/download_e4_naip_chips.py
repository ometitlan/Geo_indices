"""Download the indexed E4 NAIP windows as resumable 224 x 224 RGB chips.

The input inventory is produced by ``index_e4_naip_stac.py``.  Pixels are read
directly from remote Cloud Optimized GeoTIFF windows, so complete NAIP tiles are
never downloaded.  Existing valid JPEGs are skipped and every run rebuilds a
local status manifest for the complete inventory.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time
from typing import Dict, Iterable, List, Tuple
from urllib.parse import urlparse

import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY = (
    PROJECT_ROOT
    / "data/processed/e4/tract_chip_naip_inventory_2017_2022.jsonl"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data/raw/e4/naip_tract_chips_2017_2022"
DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "data/processed/e4/tract_chip_naip_download_status_2017_2022.jsonl"
)
DEFAULT_AUDIT = (
    PROJECT_ROOT
    / "data/processed/e4/tract_chip_naip_download_status_2017_2022_audit.json"
)
AREA_CRS = "EPSG:5070"


def resolve(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"JSONL vacio: {path}")
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def request_session() -> requests.Session:
    value = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.8,
        status_forcelist=(403, 429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    value.mount("https://", HTTPAdapter(max_retries=retry))
    value.headers.update({"User-Agent": "Geo-indices-E4-research/1.0"})
    return value


class SASTokenProvider:
    """Thread-safe, renewable Planetary Computer SAS token cache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens: Dict[Tuple[str, str], Tuple[str, datetime]] = {}
        self._session = request_session()

    @staticmethod
    def storage_location(asset_href: str) -> Tuple[str, str]:
        parsed = urlparse(asset_href)
        account = parsed.netloc.split(".")[0]
        parts = [part for part in parsed.path.split("/") if part]
        if not account or not parts:
            raise ValueError(f"No se pudo interpretar el asset NAIP: {asset_href}")
        return account, parts[0]

    def sign(self, asset_href: str) -> str:
        account, container = self.storage_location(asset_href)
        key = (account, container)
        now = datetime.now(timezone.utc)
        with self._lock:
            cached = self._tokens.get(key)
            if cached is None or cached[1] <= now + timedelta(minutes=10):
                endpoint = (
                    "https://planetarycomputer.microsoft.com/api/sas/v1/token/"
                    f"{account}/{container}"
                )
                response = self._session.get(endpoint, timeout=60)
                response.raise_for_status()
                payload = response.json()
                token = str(payload["token"]).lstrip("?")
                raw_expiry = payload.get("msft:expiry") or payload.get("expiry")
                if raw_expiry:
                    expiry = datetime.fromisoformat(
                        str(raw_expiry).replace("Z", "+00:00")
                    )
                else:
                    expiry = now + timedelta(minutes=45)
                self._tokens[key] = (token, expiry)
            token = self._tokens[key][0]
        separator = "&" if "?" in asset_href else "?"
        return f"{asset_href}{separator}{token}"


def chip_path(output_root: Path, row: Dict) -> Path:
    return output_root / str(row["tract_geoid"]) / f"{row['sample_id']}.jpg"


def valid_jpeg(path: Path, expected_size: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.mode == "RGB" and image.size == (expected_size, expected_size)
    except (OSError, ValueError):
        return False


def write_chip(
    vrt: WarpedVRT,
    row: Dict,
    output_path: Path,
    output_pixels: int,
    jpeg_quality: int,
    minimum_valid_fraction: float,
) -> float:
    left, bottom, right, top = map(float, row["bounds_5070"])
    window = from_bounds(left, bottom, right, top, transform=vrt.transform)
    rgb = vrt.read(
        indexes=(1, 2, 3),
        window=window,
        out_shape=(3, output_pixels, output_pixels),
        resampling=Resampling.bilinear,
    )
    mask = vrt.dataset_mask(
        window=window,
        out_shape=(output_pixels, output_pixels),
        resampling=Resampling.nearest,
    )
    valid_fraction = float(np.count_nonzero(mask) / mask.size)
    if valid_fraction < minimum_valid_fraction:
        raise ValueError(
            f"valid_fraction={valid_fraction:.6f} < {minimum_valid_fraction:.6f}"
        )
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    image = Image.fromarray(np.moveaxis(rgb, 0, -1), mode="RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    image.save(temporary, format="JPEG", quality=jpeg_quality, subsampling=0)
    temporary.replace(output_path)
    return valid_fraction


def download_asset_group(
    asset_href: str,
    rows: List[Dict],
    output_root: Path,
    token_provider: SASTokenProvider,
    output_pixels: int,
    jpeg_quality: int,
    minimum_valid_fraction: float,
) -> Tuple[List[Dict], List[Dict]]:
    completed: List[Dict] = []
    failures: List[Dict] = []
    pending = [
        row
        for row in rows
        if not valid_jpeg(chip_path(output_root, row), output_pixels)
    ]
    if not pending:
        return completed, failures
    try:
        signed_href = token_provider.sign(asset_href)
        environment = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "GDAL_HTTP_MULTIRANGE": "YES",
            "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
            "GDAL_HTTP_TIMEOUT": "60",
            "GDAL_HTTP_MAX_RETRY": "5",
            "GDAL_HTTP_RETRY_DELAY": "2",
        }
        with rasterio.Env(**environment):
            with rasterio.open(signed_href) as source:
                if source.count < 3:
                    raise ValueError(f"COG con {source.count} bandas: {asset_href}")
                with WarpedVRT(source, crs=AREA_CRS) as vrt:
                    for row in pending:
                        try:
                            fraction = write_chip(
                                vrt,
                                row,
                                chip_path(output_root, row),
                                output_pixels,
                                jpeg_quality,
                                minimum_valid_fraction,
                            )
                            completed.append(
                                {
                                    "sample_id": row["sample_id"],
                                    "valid_pixel_fraction": fraction,
                                }
                            )
                        except Exception as error:  # preserve all per-chip failures
                            failures.append(
                                {
                                    "sample_id": row["sample_id"],
                                    "error": f"{type(error).__name__}: {error}",
                                }
                            )
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        failures.extend(
            {"sample_id": row["sample_id"], "error": message} for row in pending
        )
    return completed, failures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Descarga reanudable de ventanas NAIP E4 desde COG remotos."
    )
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-chips", type=int)
    parser.add_argument("--tract-geoid", action="append", default=[])
    parser.add_argument("--output-pixels", type=int, default=224)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--minimum-valid-fraction", type=float, default=0.99)
    args = parser.parse_args()

    if args.workers < 1:
        raise ValueError("workers debe ser >= 1")
    if args.max_chips is not None and args.max_chips < 1:
        raise ValueError("max-chips debe ser >= 1")
    if args.output_pixels < 1:
        raise ValueError("output-pixels debe ser >= 1")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("jpeg-quality debe estar entre 1 y 100")
    if not 0 < args.minimum_valid_fraction <= 1:
        raise ValueError("minimum-valid-fraction debe estar en (0,1]")

    inventory_path = resolve(args.inventory)
    output_root = resolve(args.output_root)
    output_manifest = resolve(args.output_manifest)
    output_audit = resolve(args.output_audit)
    rows = read_jsonl(inventory_path)
    selected = [row for row in rows if row.get("imagery_status") == "indexed"]
    if args.tract_geoid:
        requested = set(map(str, args.tract_geoid))
        known = {str(row["tract_geoid"]) for row in rows}
        unknown = requested.difference(known)
        if unknown:
            raise ValueError(f"Tractos desconocidos: {sorted(unknown)}")
        selected = [row for row in selected if str(row["tract_geoid"]) in requested]
    selected.sort(key=lambda row: (str(row["tract_geoid"]), int(row["grid_rank"])))
    if args.max_chips is not None:
        selected = selected[: args.max_chips]

    existing_before = sum(
        valid_jpeg(chip_path(output_root, row), args.output_pixels) for row in selected
    )
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for row in selected:
        groups[str(row["naip_asset_href"])].append(row)

    started = time.perf_counter()
    provider = SASTokenProvider()
    completed: List[Dict] = []
    failures: List[Dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_asset_group,
                href,
                group_rows,
                output_root,
                provider,
                args.output_pixels,
                args.jpeg_quality,
                args.minimum_valid_fraction,
            ): href
            for href, group_rows in groups.items()
        }
        finished_groups = 0
        for future in as_completed(futures):
            group_completed, group_failures = future.result()
            completed.extend(group_completed)
            failures.extend(group_failures)
            finished_groups += 1
            if finished_groups % 25 == 0 or finished_groups == len(futures):
                print(
                    f"Assets {finished_groups}/{len(futures)}; "
                    f"nuevos={len(completed)}; errores={len(failures)}",
                    flush=True,
                )

    failure_by_id = {row["sample_id"]: row["error"] for row in failures}
    complete_by_id = {
        row["sample_id"]: row["valid_pixel_fraction"] for row in completed
    }
    status_rows: List[Dict] = []
    downloaded_total = 0
    unavailable_total = 0
    for row in rows:
        result = dict(row)
        path = chip_path(output_root, row)
        result["local_image_path"] = None
        result["local_file_bytes"] = None
        result["valid_pixel_fraction"] = complete_by_id.get(row["sample_id"])
        if row.get("imagery_status") != "indexed":
            result["download_status"] = "unavailable"
            unavailable_total += 1
        elif valid_jpeg(path, args.output_pixels):
            result["download_status"] = "downloaded"
            result["local_image_path"] = path.relative_to(PROJECT_ROOT).as_posix()
            result["local_file_bytes"] = path.stat().st_size
            downloaded_total += 1
        elif row["sample_id"] in failure_by_id:
            result["download_status"] = "failed"
            result["download_error"] = failure_by_id[row["sample_id"]]
        else:
            result["download_status"] = "pending"
        status_rows.append(result)

    write_jsonl(output_manifest, status_rows)
    elapsed = time.perf_counter() - started
    indexed_total = sum(row.get("imagery_status") == "indexed" for row in rows)
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inventory": inventory_path.relative_to(PROJECT_ROOT).as_posix(),
        "output_root": output_root.relative_to(PROJECT_ROOT).as_posix(),
        "parameters": {
            "workers": args.workers,
            "max_chips": args.max_chips,
            "tract_geoid": list(map(str, args.tract_geoid)),
            "output_pixels": args.output_pixels,
            "jpeg_quality": args.jpeg_quality,
            "minimum_valid_fraction": args.minimum_valid_fraction,
        },
        "inventory_rows": len(rows),
        "indexed_rows": indexed_total,
        "unavailable_rows": unavailable_total,
        "selected_this_run": len(selected),
        "existing_selected_before_run": existing_before,
        "downloaded_this_run": len(completed),
        "failures_this_run": len(failures),
        "downloaded_total": downloaded_total,
        "pending_total": indexed_total - downloaded_total,
        "bytes_downloaded_dataset": sum(
            int(row.get("local_file_bytes") or 0) for row in status_rows
        ),
        "elapsed_seconds": elapsed,
        "failure_examples": failures[:20],
    }
    output_audit.parent.mkdir(parents=True, exist_ok=True)
    temporary_audit = output_audit.with_suffix(output_audit.suffix + ".tmp")
    temporary_audit.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary_audit.replace(output_audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
