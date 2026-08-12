# E3 Scripts

Reserved for dense prediction.

E3 should be the first stage for pixel-level segmentation or weakly supervised
superresolution experiments.

Expected direction:

- Model output: `H x W x C` class probabilities.
- Loss: aggregate dense predictions to NLCD/block proportions.
- Evaluation: independent manual labels or a separate high-resolution reference.
