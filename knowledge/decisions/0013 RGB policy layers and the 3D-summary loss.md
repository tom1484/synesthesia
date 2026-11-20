# 0013 RGB policy layers and the 3D-summary loss

Date: 2026-11-20. Status: accepted by the agent (the paper plan fixes the sizes, not the layers;
revisit only before the first RGB policy is trained). Resolves "The RGB policy's compression and fusion
layers" in [[project/Open Questions]]. Code: `dml/policies/rgb.py`, `dml/losses/policy.py`.

## Decision

- **Compression to 256:** each ViT patch token goes through LayerNorm, Linear(C → 16), GELU; the 14 × 14
  grid is flattened and a Linear maps it to 256. [CLS] is not used.
- **Fusion:** Linear(256 + 340 → 512), GELU, Linear(→ 256): the fused vector. The 340 inputs are upstream's
  student observation (joints, 16 touch sensors, rotation axis, previous targets, 4 stacked frames),
  normalized with fixed train-split statistics.
- **Action network:** the depth policy's: ELU MLP 512 → 256 → 256 on [fused, normalized obs], then a
  linear action mean.
- **Frozen encoder (Experiment 3):** only the ViT is frozen; compression, fusion and actor train.
- **Losses:** upstream's BC loss (squared error to the depth policy's clamped action mean, summed over
  dimensions). For `act-3d`, plus `summary_weight` × (0.9 × (1 − cosine) + 0.1 × smooth L1) between the
  fused vector and the depth policy's summary normalized per channel with train-split statistics
  (Theia's recipe, as for encoder pretraining). The summary loss is logged for `act` too.

## Why

- **Keeping position:** where the object sits relative to the fingers is the information the 3D summary
  carries; average pooling or [CLS] would discard the patch layout.
- **Normalizing the summary:** the PointNet's max-pooled channels have arbitrary scales, so a raw squared
  error would be dominated by a few channels; cosine and smooth L1 on normalized targets match how the
  encoders are pretrained.

## Alternatives rejected

- Mean pooling or [CLS] → Linear: loses spatial layout.
- Attention pooling with learned queries: more parameters and choices for no clear gain at this scale.
