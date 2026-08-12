# E1 Chip Proportions

## Scope

E1 is complete as a chip-level exploratory baseline. It is not pixel-level
segmentation and it is not a superresolution algorithm.

The task is:

```text
input:  NAIP RGB chip, 224 x 224 px
target: area-weighted NLCD-derived proportions
output: [vegetation, soil/barren, water, urban] for the whole chip
```

The `soil` label in E1 means NLCD 31 (`Barren Land`). It should be renamed or
split in E2, because it is not a general soil class.

## Data

```text
raw pairs:        data/raw/e0/<region>/naip.tif
                  data/raw/e0/<region>/nlcd.tif
chip manifest:   data/processed/e1/chips.jsonl
reference regions:   78
reference chips:     13023
```

The E1 `nlcd.tif` files are already collapsed to 4 classes in Earth Engine.
For E2, preserve raw NLCD classes and do class mapping locally.

## Model

```text
backbone: DINOv3 ViT, frozen
features: pooler + spatial mean/max/std
head: MLP for historical E1 reference run
loss: 0.5 * KL(target || pred) + 0.5 * RMSE
unit of prediction: one distribution per chip
```

The code also has a residual head option for later comparisons, but the archived
5-epoch E1 reference used the earlier flat MLP head.

## Exploratory Reference Run

```text
outputs/e1/runs/e1_reference_78regions_5ep_region_split_balanced/
```

Held-out region split:

```text
train: 10379 chips
val:    1299 chips
test:   1345 chips
```

Metrics regenerated with `test_metrics_full.json`:

```text
test_loss:    0.3568505
overall_mae:  0.0984011
overall_rmse: 0.2350257
pearson:      0.8230947
```

Class MAE:

```text
vegetation: 0.1356373
soil:       0.0982406
water:      0.1115282
urban:      0.0481984
```

Class Pearson:

```text
vegetation: 0.8073232
soil:       0.8092051
water:      0.6733516
urban:      0.9637270
```

Region-mean metrics:

```text
overall_mae:     0.0737453
overall_rmse:    0.1646792
overall_pearson: 0.8954931
```

Region-mean class Pearson:

```text
vegetation: 0.9229544
soil:       0.9375480
water:      0.7091983
urban:      0.9922234
```

Run `scripts/e1/evaluate_e1_run.py` to regenerate full metrics with Pearson
and region-level aggregates:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\evaluate_e1_run.py --run-dir outputs\e1\runs\e1_reference_78regions_5ep_region_split_balanced
```

The checkpoints for this reference were deleted intentionally because this is
not a serious final model. Metrics/config/history are kept as the record.

## Serious E1 Criteria

A serious E1 run should wait until the database is completed and the richer
taxonomy is available. Minimum bar:

```text
epochs:        >= 100, or early stopping with patience documented
split:         geographic train/val/test split
classes:       richer than the 4-class E1 collapse
baselines:     mean, spectral/statistical, small CNN/downconv, DINO head
metrics:       MAE, RMSE, Pearson by chip and region, per-class bias
artifacts:     config, history, metrics, and selected best checkpoint
```

## Interpretation

E1 is useful because it proves the data path and a weak-label proportion target
can be learned. It is not enough to claim pixel-level mapping, segmentation, or
patentable superresolution.

What E1 does support:

- DINOv3 features carry useful information for NAIP/NLCD composition.
- Region-level evaluation is stronger than random chip splits.
- Water and vegetation need more careful calibration than urban.
- The strongest weakness is systematic water underprediction and vegetation
  overprediction in the held-out regions.

What E1 does not support:

- Pixel-level correctness.
- Boundaries inside chips.
- A new superresolution method.
- Independent validation against manual labels.

## Close Criteria

- Data export and local organization are documented.
- Manifest generation is reproducible.
- Training script saves config, history, best and last checkpoint.
- Evaluation script can rescore old runs with Pearson.
- E2/E3 directories are separated from E1.
