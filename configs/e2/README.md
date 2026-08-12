# E2 Configs

The trainer currently records CLI arguments in each run's `config.json`.

## Dataset Expansion V2

New raw-data regions are cataloged in:

```text
configs/e2/e2_expansion_regions_v2.json
```

The catalog is the source of truth for the generated Earth Engine script:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\generate_gee_e2_expansion_export.py
```

Generated output:

```text
scripts/gee/e2_export_expansion_regions.js
```

After discarding one failed water export, the V2 expansion contains 47 complete
AOIs: 8 each for `tree`, `low_vegetation`, `crop`, `barren`, and `urban`, plus
7 for `water`.

## Dataset Expansion V3 Screening

V3 screens many small candidate AOIs before downloading NAIP:

```text
configs/e2/e2_expansion_v3_screening.json
```

Generate the Earth Engine screening script:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\generate_gee_e2_expansion_screening.py
```

After downloading the screening CSV from Drive, select candidates:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\select_e2_expansion_candidates.py --csv <ruta_csv>
```

This creates:

```text
configs/e2/e2_expansion_regions_v3_selected.json
outputs/e2/dataset_expansion/e2_expansion_v3_selected_summary.csv
```

Reference geographic split for `e2_6class`:

```text
validation:
soil_bingham_mine_ut
soil_red_desert_wy
urban_boston_ma
urban_salt_lake_city_ut
vegetation_north_dakota_cropland
vegetation_oregon_forest
water_great_salt_lake_ut
water_lake_pontchartrain_la

test:
soil_black_rock_nv
soil_morenci_mine_az
urban_las_vegas_nv
urban_san_francisco_ca
vegetation_kansas_cropland
vegetation_vermont_forest
water_florida_keys_fl
water_lake_michigan_wi
```

This preserves dominant examples of all six classes in validation and test.
