# E2 Dataset And Taxonomy

## Goal

Build the next dataset without baking the 4-class collapse into Earth Engine.
E2 should preserve raw NLCD codes, then derive experiment targets locally.

## Why

E1 was useful but too coarse:

- `soil` actually means NLCD 31 (`Barren Land`).
- shrub/scrub, wetlands, crops, forest and grassland were collapsed into
  vegetation.
- The model underpredicts water in held-out regions.
- Evaluation is still against NLCD-derived targets, not independent truth.
- Several AOIs selected by name are not dominated by the intended NLCD class,
  so a serious run needs dataset auditing before training longer.

## Proposed Layout

```text
data/raw/e0/<region>/naip.tif
data/raw/e0/<region>/nlcd_raw.tif
data/processed/e2/chips_<taxonomy>.jsonl
outputs/e2/<run_name>/
```

## Implemented Taxonomies

Start with two local mappings:

```text
e2_4class: vegetation, barren, water, urban
e2_6class: tree, low_vegetation, crop, barren, water, urban
```

The raw raster path and taxonomy are recorded in each chip record, so mappings
can be regenerated without re-exporting data.

## E2 Six-Class Dataset

The first generated manifest is:

```text
data/processed/e2/chips_e2_6class.jsonl
regions: 78
chips:   12,760
chip:    224 x 224 px
stride:  224 px
minimum valid NLCD area: 0.80
```

Frozen enhanced DINOv3 features were extracted once for all manifest rows:

```text
data/processed/e2/features/e2_6class_dinov3_vitl14_enhanced/features.npy
shape: 12,760 x 1,536
dtype: float32
size:  approximately 75 MB
extraction time: 84 seconds
```

The cache is tied to the manifest and model weights through SHA-256 hashes in
`metadata.json`. It stores global chip descriptors (`pooler`, spatial mean,
maximum and standard deviation). It is suitable for fast proportion-head
experiments, but it does not preserve the `14 x 14` spatial token grid required
for dense mapping.

Global target support:

```text
class             mean target   dominant chips   >=80% chips
tree                 0.0503              636            328
low_vegetation       0.2563            3,298          2,614
crop                 0.1100            1,493          1,075
barren               0.1093            1,395          1,065
water                0.1486            1,890          1,704
urban                0.3255            4,048          3,676
```

The weakest class is `tree`, but it still has enough dominant chips for a
first frozen-backbone baseline. Use the balanced sampler.

## Region Audit

AOI names are descriptive metadata, not labels. Of the 75 regions with a
`soil_`, `water_`, `urban_`, or `vegetation_` prefix:

```text
prefix agrees with mean NLCD target: 44
mixed or different dominant target:  31
```

Examples include `soil_carrizo_plain_ca` being mostly low vegetation and
`water_rio_grande_tx` being almost entirely urban in NLCD. Do not filter or
relabel chips from the region name. The raster-derived target remains the
source of supervision.

The full audit is reproducible with:

```powershell
$valRegions = "soil_bingham_mine_ut,soil_red_desert_wy,urban_boston_ma,urban_salt_lake_city_ut,vegetation_north_dakota_cropland,vegetation_oregon_forest,water_great_salt_lake_ut,water_lake_pontchartrain_la"
$testRegions = "soil_black_rock_nv,soil_morenci_mine_az,urban_las_vegas_nv,urban_san_francisco_ca,vegetation_kansas_cropland,vegetation_vermont_forest,water_florida_keys_fl,water_lake_michigan_wi"
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\audit_e2_manifest.py --val-regions $valRegions --test-regions $testRegions
```

The proposed split contains all six dominant classes:

```text
train:      10,151 chips, 62 regions
validation:  1,278 chips,  8 regions
test:        1,331 chips,  8 regions
```

A one-epoch, 64-chip CUDA smoke test completed successfully with the residual
six-output head.

The first full five-epoch pilot is recorded in
`docs/experiments/e2_6class_pilot5_results.md`. It substantially beats the
constant baseline, but exposes weak `low_vegetation` calibration and systematic
water underprediction. A 100-epoch run should not reuse the pilot configuration
unchanged.

## Commands

Export from GEE with `EXPORT_NLCD_RAW = true`, then organize:

```powershell
python scripts\e0\organize_gee_e0_exports.py --source <carpeta_descargas>
```

Build a richer target manifest:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\build_e2_multiclass_manifest.py --taxonomy e2_6class
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\summarize_e1_manifest.py --manifest data\processed\e2\chips_e2_6class.jsonl
```

Then train with the normal E1 trainer:

```powershell
$valRegions = "soil_bingham_mine_ut,soil_red_desert_wy,urban_boston_ma,urban_salt_lake_city_ut,vegetation_north_dakota_cropland,vegetation_oregon_forest,water_great_salt_lake_ut,water_lake_pontchartrain_la"
$testRegions = "soil_black_rock_nv,soil_morenci_mine_az,urban_las_vegas_nv,urban_san_francisco_ca,vegetation_kansas_cropland,vegetation_vermont_forest,water_florida_keys_fl,water_lake_michigan_wi"
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\train_e1_enhanced.py --manifest data\processed\e2\chips_e2_6class.jsonl --output-dir outputs\e2\runs\e2_6class_vit_l14_frozen_region_split_seed42 --epochs 100 --batch-size 16 --balanced-sampler --val-regions $valRegions --test-regions $testRegions
```

## Done Criteria

- Raw NLCD exists for all 78 regions.
- The six-class manifest and audit are reproducible.
- Train, validation and test contain support for all six classes.
- The serious run uses a frozen backbone, balanced sampling and geographic
  holdouts.
- Evaluation reports chip-level and region-level metrics per class.
