# 0017 Starting policy table, recording noise and a matched-budget depth control

Date: 2026-11-22. Status: decided by the user (2026-11-21/22). Overrides the run lists of
[[project/Paper Plan]] Experiments 2, 3 and 5 for now; the full 26-policy table stays in
[[experiments/Experiment Plan]] step 9 for later, if time and money allow.

## Decision

1. **Start with 10 policies**, all on `paired-data-v1` (640 k samples), seed 0, 20 epochs:

   | # | Experiment | Input / encoder | Target | Encoder |
   | --- | --- | --- | --- | --- |
   | 1–6 | 2 | RGB: none, DINOv2, DINOv2 + Depth Anything (ViT-Tiny) | act, act-3d | fine-tuned |
   | 7–8 | 3 | RGB: DINOv2 + Depth Anything (ViT-Tiny) | act, act-3d | frozen |
   | 9 | 5 | RGB: DINOv2 + Depth Anything (ViT-Small) | act-3d | fine-tuned |
   | 10 | 1 (control) | point cloud: the depth policy's PointNet | act | trained |

   About 8.5 h of training on `x4090` (about $4.30). Dropped for now: seeds 1–2 of Experiment 2, the
   DINOv2 and random frozen encoders, ViT-Small with `act`.
2. **Paired data is recorded with `expert-v2`'s per-action noise** (sigma 0.07–0.49 on the hand, about
   1.0 on the arm), labels being the depth policy's mean actions, as `expert-demos` was recorded for the
   depth policy. The depth policy's own sigma is untrained (1.0 everywhere): with it, 75% of samples came
   from the first 50 steps of an episode; with the expert's, 13% (median step 159).
3. **A matched-budget depth control (policy 10):** the depth policy's network (PointNet 6 → 64 → 256 and
   the 512 → 256 → 256 MLP) trained with the RGB recipe on the same paired data, from its stored point
   clouds (`policy.input=pointcloud`; `dml/policies/pointcloud.py`; evaluated with `driver=pc`).

## Why

- **Smaller table:** each secondary question needs one contrast, not a full grid. Frozen against
  fine-tuned needs one encoder (DINOv2 + Depth Anything); a larger encoder needs the full method only
  (`act-3d`, fine-tuned). One seed first; more seeds and cells later on the same data.
- **640 k samples:** one frame every 8 steps covers 5.12 M simulation steps, the depth policy's data
  coverage; and it keeps the full table affordable later (about $7.50 more).
- **Experiment 1 and budget:** the depth policy processed about 1 billion samples (5,000 BC iterations),
  each RGB policy about 12 M (20 epochs × 609 k). The control has the RGB recipe and budget and differs
  only in its input, so RGB against the control isolates the modality, and the control against the
  depth policy measures what the larger budget bought. The paper states that this course project could
  not afford to match the depth policy's budget.

## Alternatives rejected

- **All 26 policies at once:** about $11.40 of training before any result.
- **Mean actions for paired data:** cleaner but narrower states than the depth policy's own data had.
- **Evaluating the depth policy's early BC checkpoints as the control:** different recipe and teacher.
