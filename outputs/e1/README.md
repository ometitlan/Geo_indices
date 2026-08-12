# E1 Outputs

Archived E1 runs live in:

```text
outputs/e1/runs/<run_name>/
```

Exploratory E1 reference run:

```text
outputs/e1/runs/e1_reference_78regions_5ep_region_split_balanced/
```

This is not a final model. It is a 5-epoch reference used to verify the
pipeline and metrics before the larger multiclass E2 dataset was built.

Each run should contain:

```text
config.json
history.jsonl
best_model.pt
last_model.pt
test_metrics.json
test_metrics_full.json
```

All run contents remain local under the repository policy. Results that matter
for a project decision must be summarized in `docs/experiments/`.
