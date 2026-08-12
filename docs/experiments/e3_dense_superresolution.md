# E3 Dense Superresolution

## Goal

Move from chip-level proportions to dense prediction:

```text
input:  NAIP image/chip
output: H x W x C probabilities
loss:   aggregate dense probabilities to NLCD/block proportions
```

This is the first stage that can be framed as weakly supervised segmentation or
superresolution.

## Required Baselines

E3 should not start with only a DINO decoder. Compare against:

- mean/proportion baseline
- spectral feature baseline
- small CNN/downconv model
- U-Net-style dense model
- DINO dense-token decoder

## Evaluation

NLCD consistency is not enough. E3 needs at least one independent check:

- small manual point sample
- manual polygon/chip labels
- external high-resolution reference for a limited area

## Done Criteria

- Dense model produces non-trivial maps, not only chip proportions.
- Loss is documented at both pixel and aggregate levels.
- Evaluation includes NLCD consistency and independent validation.
- Comparison to E1 makes clear whether dense prediction adds information.
