# E2 Token-Only Weak Supervision

## Objective

Estimate the six NLCD proportions of each NAIP chip while retaining a spatial
prediction at the DINOv3 token scale.

This is weak supervision: the reference target describes the complete chip,
not the class of each individual token.

## Model

For a `224 x 224` chip, frozen DINOv3 ViT-S/16 produces 196 contextualized
spatial tokens arranged as a `14 x 14` grid. Each token has 384 features.

The same small MLP is applied independently to every contextualized token:

```text
LayerNorm(384) -> Linear(384, 128) -> GELU -> Dropout -> Linear(128, 6)
```

For token `t`:

```text
p_t = softmax(head(z_t))
```

The predicted chip composition is:

```text
p_chip = mean_t(p_t)
```

This aggregation preserves the interpretation that every token contributes
one probability distribution and that all contributions sum to the chip
distribution.

In Deep Sets notation this experiment is:

```text
rho(mean_t(phi(z_t)))
```

where `phi` is the shared token classifier and `rho` is the identity. Adding a
learned `rho` is possible, but it changes the interpretation: `rho` could
correct the aggregate even when the individual token outputs are not calibrated
class probabilities.

## Loss

The first experiment uses:

```text
loss = 0.7 * Jensen-Shannon(p_chip, target) + 0.3 * RMSE(p_chip, target)
```

The Jensen-Shannon term compares distributions. RMSE keeps direct pressure on
the numerical fraction error.

## First Run

```text
experiment: e2_6class_token_only_jsrmse_seed42
epochs: 50
best epoch: 14
trainable parameters: 50,822
elapsed: 116.9 seconds
```

| Split | MAE | RMSE | Pearson macro | Dominant accuracy |
|---|---:|---:|---:|---:|
| Validation | 0.0762 | 0.2027 | 0.7810 | 0.7567 |
| Test exploratorio | 0.0810 | 0.2115 | 0.7728 | 0.7791 |

The training curve shows overfitting after approximately epoch 14. Training
MAE continues falling while geographic validation MAE rises. This is why
`best.pt`, rather than `last.pt`, is the checkpoint for evaluation.

## Main Findings

- `urban`, `tree`, and validation `water` are the strongest classes.
- `low_vegetation` remains the weakest class and is overestimated.
- Mixed chips are harder than nearly pure chips: test MAE is `0.1101` for
  mixed chips versus `0.0751` for chips with maximum target fraction at least
  `0.8`.
- Mixed test chips use about `1.63` token argmax classes on average, and only
  `17.7%` collapse to one argmax class. The head is therefore learning some
  spatial variation rather than repeating one chip prediction everywhere.
- Florida Keys is a clear geographic failure: shallow water is frequently
  confused with low vegetation or barren appearance.

## Instance-Level Proxy Reading

The added curves expose behavior that bag MAE alone did not show:

| Proxy | Epoch 2 validation | Epoch 14 validation | Epoch 50 validation |
|---|---:|---:|---:|
| Hard token-histogram MAE | 0.0761 | 0.0781 | 0.0870 |
| Pure-chip token agreement | 0.8466 | 0.8379 | 0.8131 |
| Token entropy | 0.2565 | 0.1557 | 0.1203 |
| Argmax classes per mixed chip | 1.9281 | 2.0935 | 1.9640 |

On training data, hard token-histogram MAE falls from `0.0674` to `0.0188`
and pure-chip agreement rises from `0.8855` to `0.9931`. Validation does not
follow that improvement. The classifier becomes increasingly confident and
fits individual token assignments in train, but those assignments overfit
geography earlier than the bag-level validation optimum.

At the selected epoch 14:

- Validation bag MAE is `0.0762`.
- Validation hard token-histogram MAE is `0.0781`.
- Validation pure-chip token agreement is `0.8379`.
- Mixed validation chips use `2.09` argmax classes on average.

Consequently, epoch 14 is best for composition prediction, not necessarily
the best checkpoint for token classification. Selecting a spatial checkpoint
requires a separate trusted token-level validation signal or an explicitly
defined multi-objective criterion.

## Interpretation Limit

Token maps are not validated segmentation maps. The loss only constrains
their mean, so multiple local assignments can reproduce the same chip
composition. DINOv3 tokens also include context from the whole chip through
self-attention.

Because each `z_t` is already contextualized and position-aware, this is not
a strict Deep Sets model over independent raw patches. The shared MLP behaves
like the element function, but each element already contains information from
the complete chip.

Training curves therefore include instance-level proxies in addition to the
bag loss:

- MAE between the hard token-class histogram and the real chip mixture.
- Token agreement with the dominant class for chips with purity at least
  `0.98`.
- Normalized token entropy.
- Number of token argmax classes used in mixed chips.

These diagnostics reveal collapse or uniform soft predictions, but they are
not token accuracy because mixed chips still lack spatial labels.

The native result is a `14 x 14` contextual map, approximately one token per
`16 x 16` NAIP pixels. Pixel-level claims require E3 supervision or another
spatial constraint.

## Artifacts

```text
outputs/e2/runs/e2_6class_token_only_jsrmse_seed42/
  checkpoints/best.pt
  checkpoints/last.pt
  metrics/
  predictions/
  figures/
  source_snapshot/
  config.json
  split.json
  token_metadata.json
  summary.md
```

The prediction files preserve both chip probabilities and the 196 token
probability vectors for later spatial analysis.

## Robustness Follow-Up

The geographic five-fold follow-up, including embedded figures and the
pure-chip analysis, is documented in:

```text
docs/experiments/e2_token_groupkfold_v1.md
```
