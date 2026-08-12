"""Organiza exports E0 de Google Earth Engine.

Entrada esperada:
    e0_<region>_naip.tif
    e0_<region>_nlcd.tif      (opcional para E2)
    e0_<region>_nlcd_raw.tif  (recomendado para E2)

Tambien acepta descargas parciales. Una region incompleta no entra al manifest
E2 hasta que tenga naip.tif y nlcd_raw.tif, pero dejar el archivo parcial en
destino permite completar despues con una descarga suelta.

Salida:
    data/raw/e0/<region>/naip.tif
    data/raw/e0/<region>/nlcd.tif
    data/raw/e0/<region>/nlcd_raw.tif
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Dict


PATTERN = re.compile(r"^e0_(?P<region>.+)_(?P<kind>naip|nlcd_raw|nlcd)(?:-\d+)?\.tif$", re.IGNORECASE)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_exports(source: Path) -> Dict[str, Dict[str, Path]]:
    found: Dict[str, Dict[str, Path]] = {}
    for path in sorted(source.glob("*.tif")):
        match = PATTERN.match(path.name)
        if not match:
            continue
        region = match.group("region").lower()
        kind = match.group("kind").lower()
        found.setdefault(region, {})[kind] = path
    return found


def organize(source: Path, output_root: Path, overwrite: bool = False) -> None:
    source = source.expanduser().resolve()
    output_root = output_root.expanduser().resolve()

    if not source.exists():
        raise FileNotFoundError(f"No existe source: {source}")

    exports = find_exports(source)
    if not exports:
        raise FileNotFoundError(
            f"No encontre exports con patron e0_<region>_(naip|nlcd|nlcd_raw).tif en {source}"
        )

    copied = 0
    skipped = 0

    for region, files in exports.items():
        region_dir = output_root / region
        source_has_legacy_pair = {"naip", "nlcd"}.issubset(files)
        source_has_e2_pair = {"naip", "nlcd_raw"}.issubset(files)
        partial_update = bool({"naip", "nlcd", "nlcd_raw"} & set(files))

        if not (source_has_legacy_pair or source_has_e2_pair or partial_update):
            missing_for_e0 = {"naip", "nlcd"} - set(files)
            missing_for_e2 = {"naip", "nlcd_raw"} - set(files)
            print(f"WARN {region}: export incompleto; se omite")
            print(
                f"     minimo E0: faltan {sorted(missing_for_e0)}; "
                f"minimo E2: faltan {sorted(missing_for_e2)}"
            )
            skipped += 1
            continue
        if not (source_has_legacy_pair or source_has_e2_pair):
            missing_for_e2 = {"naip", "nlcd_raw"} - set(files)
            print(
                f"WARN {region}: descarga parcial; faltan "
                f"{sorted(missing_for_e2)} para E2"
            )

        region_dir.mkdir(parents=True, exist_ok=True)

        for kind in ("naip", "nlcd", "nlcd_raw"):
            if kind not in files:
                continue
            dst = region_dir / f"{kind}.tif"
            if dst.exists() and not overwrite:
                print(f"SKIP {dst} ya existe; usa --overwrite para reemplazar")
                skipped += 1
                continue
            shutil.copy2(files[kind], dst)
            print(f"OK {files[kind].name} -> {dst}")
            copied += 1

    print(f"Resumen: {copied} archivo(s) copiado(s), {skipped} omitido(s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Organizar exports E0 NAIP/NLCD desde GEE")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path.home() / "Downloads",
        help="Carpeta donde estan los GeoTIFF descargados de Google Drive",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root() / "data" / "raw" / "e0",
        help="Carpeta destino. Default: data/raw/e0",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reemplazar archivos existentes")
    args = parser.parse_args()

    organize(args.source, args.output_root, args.overwrite)


if __name__ == "__main__":
    main()
