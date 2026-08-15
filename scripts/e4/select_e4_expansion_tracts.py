"""Select a reproducible pilot of new census tracts for E4 expansion.

This stage is deliberately image-free.  It joins the local national ACS 2022
B17001 file with local TIGER/Line tract attributes, excludes tracts already in
the E4 dataset, and selects a geographically broad pilot balanced over poverty
and population-density strata.

Generated tables live under ``data/`` (ignored by Git).  The selected table is
compatible with ``plan_e4_tract_chip_grid.py`` and uses ``split=unassigned``;
the county-grouped train/validation/test split must be rebuilt only after the
new imagery and features have been merged.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapefile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACS = (
    PROJECT_ROOT
    / "data/raw/e4/census_2022/acs/acsdt5y2022-b17001.dat"
)
DEFAULT_TIGER = PROJECT_ROOT / "data/raw/e4/census_2022/tiger/tract"
DEFAULT_CURRENT = (
    PROJECT_ROOT
    / "data/processed/e4/naip_feature_dataset_2017_2022/tracts.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/processed/e4/expansion_v1"
CHIP_SIZE_M = 224.0
OBSERVED_AVERAGE_JPEG_BYTES = 26.44 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Selecciona un piloto reproducible de tractos nuevos usando ACS y "
            "TIGER locales; no consulta ni descarga imagenes."
        )
    )
    parser.add_argument("--acs", type=Path, default=DEFAULT_ACS)
    parser.add_argument("--tiger-dir", type=Path, default=DEFAULT_TIGER)
    parser.add_argument("--current-tracts", type=Path, default=DEFAULT_CURRENT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-tracts", type=int, default=200)
    parser.add_argument("--target-chips-per-tract", type=int, default=64)
    parser.add_argument("--min-universe", type=int, default=500)
    parser.add_argument("--minimum-per-state", type=int, default=4)
    parser.add_argument("--max-per-county", type=int, default=1)
    parser.add_argument(
        "--min-nominal-chip-capacity",
        type=int,
        default=0,
        help=(
            "Capacidad minima aproximada por area para entrar al sorteo. "
            "La cuadricula geometrica posterior sigue siendo la validacion real."
        ),
    )
    parser.add_argument("--poverty-bins", type=int, default=10)
    parser.add_argument("--density-bins", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-existing-counties",
        action="store_true",
        help="Permite seleccionar tractos en condados ya presentes en E4.",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def available_tiger_states(tiger_dir: Path) -> dict[str, Path]:
    states: dict[str, Path] = {}
    for state_dir in sorted(tiger_dir.iterdir()):
        if not state_dir.is_dir() or len(state_dir.name) != 2:
            continue
        path = state_dir / f"tl_2022_{state_dir.name}_tract.shp"
        if path.exists():
            states[state_dir.name] = path
    if not states:
        raise RuntimeError(f"No se encontraron shapefiles TIGER en {tiger_dir}")
    return states


def read_acs(path: Path, state_fips: set[str], min_universe: int) -> pd.DataFrame:
    columns = [
        "GEO_ID",
        "B17001_E001",
        "B17001_M001",
        "B17001_E002",
        "B17001_M002",
    ]
    table = pd.read_csv(
        path,
        sep="|",
        usecols=columns,
        dtype={"GEO_ID": "string"},
        low_memory=False,
    )
    for column in columns[1:]:
        table[column] = pd.to_numeric(table[column], errors="coerce")

    tract_mask = table["GEO_ID"].str.startswith("1400000US", na=False)
    table = table.loc[tract_mask].copy()
    table["tract_geoid"] = table["GEO_ID"].str.removeprefix("1400000US")
    table["state_fips"] = table["tract_geoid"].str[:2]
    table = table.loc[table["state_fips"].isin(state_fips)].copy()
    table = table.loc[
        table["B17001_E001"].ge(min_universe)
        & table["B17001_E002"].ge(0)
        & table["B17001_E002"].le(table["B17001_E001"])
    ].copy()
    table["poverty_rate"] = table["B17001_E002"] / table["B17001_E001"]
    return table.rename(
        columns={
            "B17001_E001": "universe_population",
            "B17001_M001": "universe_population_moe",
            "B17001_E002": "poverty_population",
            "B17001_M002": "poverty_population_moe",
        }
    )[
        [
            "tract_geoid",
            "state_fips",
            "poverty_rate",
            "poverty_population",
            "poverty_population_moe",
            "universe_population",
            "universe_population_moe",
        ]
    ]


def read_tiger_attributes(shapefiles: dict[str, Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    wanted = {
        "GEOID",
        "STATEFP",
        "COUNTYFP",
        "TRACTCE",
        "NAME",
        "ALAND",
        "AWATER",
        "INTPTLAT",
        "INTPTLON",
    }
    for state_fips, path in shapefiles.items():
        with shapefile.Reader(str(path), encoding="latin1") as reader:
            fields = [field[0] for field in reader.fields[1:]]
            missing = wanted.difference(fields)
            if missing:
                raise ValueError(f"Campos TIGER ausentes en {path}: {sorted(missing)}")
            indexes = {name: fields.index(name) for name in wanted}
            for record in reader.iterRecords():
                get = lambda name: record[indexes[name]]
                rows.append(
                    {
                        "tract_geoid": str(get("GEOID")),
                        "state_fips": str(get("STATEFP")).zfill(2),
                        "county_fips": str(get("COUNTYFP")).zfill(3),
                        "tract_code": str(get("TRACTCE")).zfill(6),
                        "tract_name": str(get("NAME")),
                        "land_area_m2": float(get("ALAND") or 0),
                        "water_area_m2": float(get("AWATER") or 0),
                        "centroid_latitude": float(get("INTPTLAT")),
                        "centroid_longitude": float(get("INTPTLON")),
                    }
                )
        print(f"[TIGER] state={state_fips} records loaded", flush=True)
    return pd.DataFrame(rows)


def add_strata(table: pd.DataFrame, poverty_bins: int, density_bins: int) -> pd.DataFrame:
    table = table.copy()
    table["poverty_decile"] = (
        pd.qcut(table["poverty_rate"], q=poverty_bins, labels=False, duplicates="drop")
        .astype(int)
        .add(1)
    )
    table["density_quintile"] = (
        pd.qcut(
            table["population_density_per_km2"],
            q=density_bins,
            labels=False,
            duplicates="drop",
        )
        .astype(int)
        .add(1)
    )
    return table


def allocate_state_quotas(
    candidates: pd.DataFrame, target: int, minimum_per_state: int
) -> dict[str, int]:
    counts = candidates.groupby("state_fips").size().sort_index()
    states = list(counts.index)
    # A state such as Delaware has fewer counties than the requested minimum.
    # Preserve one-tract-per-county and cap only that state's base quota.
    base = counts.clip(upper=minimum_per_state).astype(int)
    base_total = int(base.sum())
    if target < base_total:
        raise ValueError(
            f"target_tracts={target} no alcanza la cobertura estatal base={base_total}"
        )
    quotas = {state: int(base[state]) for state in states}
    remaining = target - base_total
    if not remaining:
        return quotas

    capacity = counts - base
    if int(capacity.sum()) < remaining:
        raise RuntimeError("No hay capacidad estatal suficiente para completar el piloto")
    ideal = remaining * capacity / capacity.sum()
    floors = np.floor(ideal).astype(int)
    for state, value in floors.items():
        quotas[state] += int(value)
    leftovers = remaining - int(floors.sum())
    remainders = (ideal - floors).sort_values(ascending=False, kind="stable")
    for state in remainders.index[:leftovers]:
        quotas[state] += 1
    return quotas


def select_balanced(
    candidates: pd.DataFrame,
    target: int,
    quotas: dict[str, int],
    max_per_county: int,
    poverty_bins: int,
    density_bins: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    work = candidates.copy()
    work["_random_key"] = rng.random(len(work))
    poverty_counts: Counter[int] = Counter()
    density_counts: Counter[int] = Counter()
    cell_counts: Counter[tuple[int, int]] = Counter()
    county_counts: Counter[str] = Counter()
    selected_indexes: list[int] = []

    poverty_target = target / poverty_bins
    density_target = target / density_bins
    cell_target = target / (poverty_bins * density_bins)

    # Interleave state slots so the global strata deficits guide every state.
    state_slots: list[str] = []
    max_quota = max(quotas.values())
    for round_index in range(max_quota):
        active = [state for state, quota in quotas.items() if quota > round_index]
        rng.shuffle(active)
        state_slots.extend(active)

    for state in state_slots:
        pool = work.loc[work["state_fips"].eq(state)].copy()
        pool = pool.loc[
            pool["county_geoid"].map(lambda value: county_counts[value] < max_per_county)
        ].copy()
        if pool.empty:
            raise RuntimeError(f"Sin candidatos restantes para state_fips={state}")

        def score(row: pd.Series) -> float:
            poverty = int(row["poverty_decile"])
            density = int(row["density_quintile"])
            poverty_deficit = (poverty_target - poverty_counts[poverty]) / poverty_target
            density_deficit = (density_target - density_counts[density]) / density_target
            cell_deficit = (cell_target - cell_counts[(poverty, density)]) / cell_target
            return (
                4.0 * poverty_deficit
                + 2.0 * density_deficit
                + 1.0 * cell_deficit
                + 1e-6 * float(row["_random_key"])
            )

        scores = pool.apply(score, axis=1)
        chosen_index = int(scores.idxmax())
        chosen = work.loc[chosen_index]
        selected_indexes.append(chosen_index)
        poverty = int(chosen["poverty_decile"])
        density = int(chosen["density_quintile"])
        poverty_counts[poverty] += 1
        density_counts[density] += 1
        cell_counts[(poverty, density)] += 1
        county_counts[str(chosen["county_geoid"])] += 1

    if len(selected_indexes) != target:
        raise AssertionError(f"Se seleccionaron {len(selected_indexes)} de {target}")
    return work.loc[selected_indexes].drop(columns="_random_key")


def counts_as_strings(series: pd.Series) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in series.value_counts().sort_index().items()
    }


def main() -> None:
    args = parse_args()
    acs_path = resolve(args.acs)
    tiger_dir = resolve(args.tiger_dir)
    current_path = resolve(args.current_tracts)
    output_dir = resolve(args.output_dir)
    for path in (acs_path, tiger_dir, current_path):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.target_tracts <= 0 or args.target_chips_per_tract <= 0:
        raise ValueError("Los objetivos deben ser positivos")
    if args.max_per_county <= 0:
        raise ValueError("max_per_county debe ser positivo")

    shapefiles = available_tiger_states(tiger_dir)
    current = pd.read_csv(
        current_path,
        dtype={
            "tract_geoid": "string",
            "state_fips": "string",
            "county_fips": "string",
            "county_geoid": "string",
        },
    )
    current["tract_geoid"] = current["tract_geoid"].str.zfill(11)
    if "county_geoid" not in current.columns:
        current["county_geoid"] = (
            current["state_fips"].str.zfill(2) + current["county_fips"].str.zfill(3)
        )
    current_tracts = set(current["tract_geoid"])
    current_counties = set(current["county_geoid"])

    print(f"[ACS] reading {acs_path}", flush=True)
    acs = read_acs(acs_path, set(shapefiles), args.min_universe)
    tiger = read_tiger_attributes(shapefiles)
    joined = acs.merge(tiger, on=["tract_geoid", "state_fips"], how="inner", validate="1:1")
    joined["county_geoid"] = joined["state_fips"] + joined["county_fips"]
    joined["land_area_km2"] = joined["land_area_m2"] / 1_000_000.0
    joined["water_area_km2"] = joined["water_area_m2"] / 1_000_000.0
    joined = joined.loc[joined["land_area_km2"].gt(0)].copy()
    joined["population_density_per_km2"] = (
        joined["universe_population"] / joined["land_area_km2"]
    )
    joined["nominal_224m_chip_capacity"] = np.floor(
        joined["land_area_m2"] / (CHIP_SIZE_M**2)
    ).astype(int)
    joined["is_current_tract"] = joined["tract_geoid"].isin(current_tracts)
    joined["is_current_county"] = joined["county_geoid"].isin(current_counties)

    eligible = joined.loc[~joined["is_current_tract"]].copy()
    if not args.allow_existing_counties:
        eligible = eligible.loc[~eligible["is_current_county"]].copy()
    # Define strata before the area-capacity filter so that "high density"
    # keeps the same meaning after excluding small tracts from selection.
    eligible = add_strata(eligible, args.poverty_bins, args.density_bins)
    eligible["passes_nominal_capacity"] = eligible[
        "nominal_224m_chip_capacity"
    ].ge(args.min_nominal_chip_capacity)
    eligible["split"] = "unassigned"
    selection_pool = eligible.loc[eligible["passes_nominal_capacity"]].copy()

    # Enforce county capacity before quota calculation.
    county_capacity = selection_pool.groupby(["state_fips", "county_geoid"]).ngroups
    if county_capacity < args.target_tracts:
        raise RuntimeError(
            f"Solo hay {county_capacity} condados elegibles para {args.target_tracts} tractos"
        )
    state_county_capacity = (
        selection_pool[["state_fips", "county_geoid"]]
        .drop_duplicates()
        .groupby("state_fips")
        .size()
    )
    quota_candidates = selection_pool.loc[
        selection_pool["state_fips"].isin(state_county_capacity.index)
    ]
    quotas = allocate_state_quotas(
        quota_candidates.drop_duplicates(["state_fips", "county_geoid"]),
        args.target_tracts,
        args.minimum_per_state,
    )
    if any(state_county_capacity[state] * args.max_per_county < quota for state, quota in quotas.items()):
        raise RuntimeError("Una cuota estatal excede la capacidad de sus condados")

    selected = select_balanced(
        selection_pool,
        args.target_tracts,
        quotas,
        args.max_per_county,
        args.poverty_bins,
        args.density_bins,
        args.seed,
    )
    selected = selected.sort_values(
        ["state_fips", "county_fips", "tract_geoid"], kind="stable"
    ).reset_index(drop=True)

    if selected["tract_geoid"].duplicated().any():
        raise AssertionError("Hay tractos duplicados")
    if selected["county_geoid"].value_counts().max() > args.max_per_county:
        raise AssertionError("Se excedio max_per_county")
    if set(selected["tract_geoid"]) & current_tracts:
        raise AssertionError("La seleccion contiene tractos actuales")
    if not args.allow_existing_counties and set(selected["county_geoid"]) & current_counties:
        raise AssertionError("La seleccion contiene condados actuales")

    ordered_columns = [
        "tract_geoid",
        "state_fips",
        "county_fips",
        "county_geoid",
        "tract_code",
        "tract_name",
        "poverty_rate",
        "poverty_population",
        "poverty_population_moe",
        "universe_population",
        "universe_population_moe",
        "land_area_km2",
        "water_area_km2",
        "population_density_per_km2",
        "nominal_224m_chip_capacity",
        "centroid_latitude",
        "centroid_longitude",
        "poverty_decile",
        "density_quintile",
        "is_current_county",
        "passes_nominal_capacity",
        "split",
    ]
    candidates_path = output_dir / "candidate_tracts.csv"
    selected_path = output_dir / "selected_tracts.csv"
    audit_path = output_dir / "selection_audit.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    eligible.sort_values("tract_geoid")[ordered_columns].to_csv(candidates_path, index=False)
    selected[ordered_columns].to_csv(selected_path, index=False)

    planned_images = len(selected) * args.target_chips_per_tract
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Select new tracts before any NAIP query or image download.",
        "sources": {
            "acs_b17001": str(acs_path),
            "acs_sha256": sha256(acs_path),
            "tiger_directory": str(tiger_dir),
            "tiger_state_count": len(shapefiles),
            "tiger_state_fips": sorted(shapefiles),
            "current_tract_table": str(current_path),
            "current_tract_table_sha256": sha256(current_path),
        },
        "parameters": {
            "target_tracts": args.target_tracts,
            "target_chips_per_tract": args.target_chips_per_tract,
            "min_universe": args.min_universe,
            "minimum_per_state": args.minimum_per_state,
            "max_per_county": args.max_per_county,
            "min_nominal_chip_capacity": args.min_nominal_chip_capacity,
            "poverty_bins": args.poverty_bins,
            "density_bins": args.density_bins,
            "seed": args.seed,
            "allow_existing_counties": args.allow_existing_counties,
        },
        "universe": {
            "acs_eligible_tracts_in_available_states": int(len(acs)),
            "joined_tracts_with_positive_land_area": int(len(joined)),
            "current_tracts": int(len(current_tracts)),
            "current_counties": int(len(current_counties)),
            "candidate_tracts_after_exclusions": int(len(eligible)),
            "candidate_counties_after_exclusions": int(eligible["county_geoid"].nunique()),
            "selection_pool_tracts_after_capacity_filter": int(len(selection_pool)),
            "selection_pool_counties_after_capacity_filter": int(
                selection_pool["county_geoid"].nunique()
            ),
        },
        "selection": {
            "tracts": int(len(selected)),
            "states": int(selected["state_fips"].nunique()),
            "counties": int(selected["county_geoid"].nunique()),
            "overlap_with_current_tracts": int(
                selected["tract_geoid"].isin(current_tracts).sum()
            ),
            "overlap_with_current_counties": int(
                selected["county_geoid"].isin(current_counties).sum()
            ),
            "state_counts": counts_as_strings(selected["state_fips"]),
            "poverty_decile_counts": counts_as_strings(selected["poverty_decile"]),
            "density_quintile_counts": counts_as_strings(selected["density_quintile"]),
            "poverty_rate": {
                "min": float(selected["poverty_rate"].min()),
                "median": float(selected["poverty_rate"].median()),
                "max": float(selected["poverty_rate"].max()),
            },
            "population_density_per_km2": {
                "min": float(selected["population_density_per_km2"].min()),
                "median": float(selected["population_density_per_km2"].median()),
                "max": float(selected["population_density_per_km2"].max()),
            },
            "nominal_chip_capacity_below_target": int(
                selected["nominal_224m_chip_capacity"]
                .lt(args.target_chips_per_tract)
                .sum()
            ),
        },
        "estimated_next_stage": {
            "maximum_images": int(planned_images),
            "average_observed_jpeg_bytes": int(OBSERVED_AVERAGE_JPEG_BYTES),
            "estimated_jpeg_storage_gib": float(
                planned_images * OBSERVED_AVERAGE_JPEG_BYTES / 1024**3
            ),
            "note": (
                "The spatial grid audit may yield fewer than the requested 64 chips "
                "for small or irregular tracts. No imagery has been downloaded."
            ),
        },
        "outputs": {
            "candidate_tracts": str(candidates_path),
            "selected_tracts": str(selected_path),
            "selection_audit": str(audit_path),
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("\nSelection complete")
    print(f"  candidates: {len(eligible):,} tracts")
    print(f"  selected:   {len(selected):,} tracts")
    print(f"  geography:  {selected['state_fips'].nunique()} states / "
          f"{selected['county_geoid'].nunique()} counties")
    print(f"  max images: {planned_images:,}")
    print(f"  est. JPEG:  {audit['estimated_next_stage']['estimated_jpeg_storage_gib']:.3f} GiB")
    print(f"  table:      {selected_path}")
    print(f"  audit:      {audit_path}")


if __name__ == "__main__":
    main()
