# E2 Scripts

E2 preserves raw NLCD land-cover codes and derives experiment taxonomies
locally.

## Expand The Raw Dataset

The E2 expansion regions are configured in:

```text
configs/e2/e2_expansion_regions_v2.json
```

Regenerate the Earth Engine script after editing the catalog:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\generate_gee_e2_expansion_export.py
```

Paste the generated script into Google Earth Engine:

```text
scripts/gee/e2_export_expansion_regions.js
```

The generated script exports `NAIP + NLCD raw` by default. `NLCD4` is optional
and disabled because E2 derives all taxonomies locally from `nlcd_raw.tif`.

After downloading the GeoTIFFs from Drive:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e0\organize_gee_e0_exports.py --source <download_folder>
```

Then rebuild the manifest:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\build_e2_multiclass_manifest.py --taxonomy e2_6class
```

## Screen A Larger V3 Expansion Before Downloading NAIP

V3 is the preferred path for growing the dataset substantially. It first
exports a CSV of candidate AOIs with NLCD class proportions, then selects only
the candidates worth downloading.

Generate the screening script:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\generate_gee_e2_expansion_screening.py
```

Run this generated file in Google Earth Engine:

```text
scripts/gee/e2_screen_expansion_v3_candidates.js
```

After downloading the CSV from Drive:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\select_e2_expansion_candidates.py --csv <ruta_csv>
```

This writes:

```text
configs/e2/e2_expansion_regions_v3_selected.json
outputs/e2/dataset_expansion/e2_expansion_v3_selected_summary.csv
```

Then generate the real NAIP + NLCD raw exporter:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\generate_gee_e2_expansion_export.py `
  --config configs\e2\e2_expansion_regions_v3_selected.json `
  --output scripts\gee\e2_export_expansion_regions_v3.js
```

## Build A Multiclass Manifest

After exporting and organizing `nlcd_raw.tif`:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\build_e2_multiclass_manifest.py --taxonomy e2_6class
```

Audit the generated manifest and a proposed geographic split:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\audit_e2_manifest.py --val-regions <regions> --test-regions <regions>
```

Extract frozen DINOv3 features once, grouped by regional GeoTIFF:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\extract_e2_features.py --device cuda
```

The output matrix preserves manifest order:

```text
data/processed/e2/features/e2_6class_dinov3_vitl14_enhanced/features.npy
data/processed/e2/features/e2_6class_dinov3_vitl14_enhanced/metadata.json
```

Create the feature-analysis notebook:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\create_e2_feature_analysis_notebook.py
```

The notebook audits class support and geographic splits, then compares a
dominant-class `LinearSVC`, a proportion `LinearSVR`, and a small proportion
MLP:

```text
notebooks/01_e2_feature_analysis_baselines.ipynb
```

Execute it with the registered project kernel:

```powershell
C:\ProgramData\Anaconda3\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\01_e2_feature_analysis_baselines.ipynb --ExecutePreprocessor.kernel_name=agro-pytorch --ExecutePreprocessor.timeout=1800
```

## Train The Global Cached-Feature Baseline

Train the reference residual head without reading NAIP chips or running
DINOv3 again:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\train_e2_feature_head.py --experiment-name e2_6class_residual_seed42 --device cuda
```

The model is selected only by geographic validation MAE. After loading the
best checkpoint, the script exports validation and exploratory-test reports.
Every experiment receives an isolated directory:

```text
outputs/e2/runs/<experiment_name>/
  config.json
  split.json
  feature_metadata.json
  training.log
  history.jsonl
  summary.md
  artifacts.json
  checkpoints/
    best.pt
    last.pt
  metrics/
    validation.json
    test.json
    summary.json
  predictions/
    validation.npz
    test.npz
  figures/
    training_history.png
    validation_*.png
    test_*.png
  source_snapshot/
    scripts/e2/train_e2_feature_head.py
    src/...
```

Experiment names are immutable: the trainer refuses to overwrite an existing
directory. Use a new name when changing architecture, loss, sampler, or seed.
The reference split is stored in:

```text
configs/e2/e2_6class_reference_split.json
```

Available taxonomies:

```text
e2_4class: vegetation, barren, water, urban
e2_6class: tree, low_vegetation, crop, barren, water, urban
e2_8class: water, urban, barren, forest, shrub_scrub, herbaceous, crop, wetland
```

The global feature head is a useful baseline, but it cannot produce a spatial
decomposition because each chip has already been reduced to one vector.

## Train The Token-Level Proportion Model

Extract the contextualized DINOv3 spatial tokens once:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\extract_e2_token_features.py --device cuda
```

The default cache contains one `14 x 14` token grid for every `224 x 224`
NAIP chip:

```text
data/processed/e2/features/e2_6class_dinov3_vits14_tokens/
  metadata.json
  tokens.npy
```

Train one shared classifier for all tokens:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\train_e2_token_head.py `
  --experiment-name e2_6class_token_only_jsrmse_seed42 `
  --device cuda `
  --epochs 50 `
  --batch-size 64
```

For token `t`, the head produces `softmax(logits_t)`. The chip prediction is
the arithmetic mean of the 196 token probability vectors. Training minimizes
`0.7 * Jensen-Shannon + 0.3 * RMSE` against the chip-level NLCD proportions.

The run directory also contains `validation_token_maps.png` and
`test_token_maps.png`. These maps are exploratory decompositions, not
pixel-level ground truth. A DINOv3 token covers approximately `16 x 16` input
pixels and is contextualized by attention over the complete chip.

Early stopping is disabled by default. All requested epochs run, while
`best.pt` is selected by geographic validation MAE. Every experiment name is
immutable and receives the same isolated artifact structure described above,
plus `token_metadata.json` and token probabilities in each prediction file.

`training_history.png` separates bag-level behavior from token-level proxies:
hard token-histogram MAE, agreement in chips with purity at least `0.98`,
token entropy, and argmax-class diversity in mixed chips. These are
diagnostics of individualization, not spatial accuracy.

## Geographic Group K-Fold

Run five geographic folds while keeping the reference test regions excluded:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_groupkfold_v1 `
  --folds 5 `
  --epochs 30 `
  --batch-size 64 `
  --device cuda
```

Use `--resume` after an interruption. Completed folds are reused and only
missing folds are trained. The consolidated `report.md` embeds the cross-fold,
per-class, and pure-chip figures.

## Add Global DINOv3 Context

The token head can also receive the aligned 1536-dimensional global cache.
The current implementation converts it into a bounded class prior and adds
the same prior to every token before softmax:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_globalprior_groupkfold_v1 `
  --folds-from outputs\e2\cross_validation\e2_6class_token_groupkfold_v1\folds.json `
  --global-feature-dir data\processed\e2\features\e2_6class_dinov3_vitl14_enhanced `
  --epochs 30 `
  --batch-size 64 `
  --device cuda
```

Compare it against the token-only OOF predictions with:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\compare_e2_global_context_oof.py
```

This uniform prior is an ablation, not the selected final architecture. It
slightly improves aggregate OOF metrics but degrades nearly pure `tree` and
`barren` chips. See `docs/experiments/e2_token_global_prior_v1.md`.

## Add Global Context As A Channel Gate

The recommended next ablation keeps the same tokens and global cache, but uses
the global vector to modulate hidden token channels instead of producing class
logits directly:

```text
h_t = shared_hidden(token_t)
g = tanh(global_encoder(global_feature))
h'_t = h_t * (1 + alpha * g)
p_chip = mean(softmax(classifier(h'_t)), tokens)
```

Prepare folders and folds without training:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\run_e2_token_groupkfold.py `
  --experiment-name e2_6class_token_global_channel_gate_v1 `
  --folds-from outputs\e2\cross_validation\e2_6class_token_groupkfold_v1\folds.json `
  --global-feature-dir data\processed\e2\features\e2_6class_dinov3_vitl14_enhanced `
  --global-fusion channel_gate `
  --global-max-scale 0.25 `
  --global-initial-scale 0.05 `
  --epochs 30 `
  --batch-size 64 `
  --device cuda `
  --prepare-only
```

Run the full experiment by removing `--prepare-only`. Compare after training:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e2\compare_e2_global_context_oof.py `
  --candidate outputs\e2\cross_validation\e2_6class_token_global_channel_gate_v1 `
  --candidate-label "Tokens + channel gate"
```

## Ablate Global Feature Blocks

The enhanced global cache is ordered as:

```text
[pooler, spatial_mean, spatial_max, spatial_std]
```

The channel-gate model can choose which blocks feed the global encoder. Run
the 50-epoch block ablation with:

```powershell
.\scripts\e2\run_e2_global_block_ablation.ps1 -Epochs 50 -Device cuda
```

This launches four controlled GroupKFold experiments using the original
token-only fold assignment:

```text
e2_6class_token_global_gate_pooler_e50      --global-feature-blocks pooler
e2_6class_token_global_gate_mean_e50        --global-feature-blocks mean
e2_6class_token_global_gate_mean_std_e50    --global-feature-blocks mean,std
e2_6class_token_global_gate_all_e50         --global-feature-blocks pooler,mean,max,std
```

Each run writes its own `report.md`, OOF figures and
`comparison_token_only/report.md`. The experiment plan is documented in
`docs/experiments/e2_global_block_ablation_e50.md`.
