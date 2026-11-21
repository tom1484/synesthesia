# 0016 Compact demonstration files

Date: 2026-11-21. Status: accepted by the agent; the user asked for a more compact format and a machine
with a bigger disk. Code: `distillation/rl_pytorch/rl_pytorch/distill/compact_demos.py` (writer in
`distill_collect.py`, reader in `distill_bc_warmup.py`, both `# dml:`), `dml/wrappers/collect_expert_demos.sh`,
`tests/test_compact_demos.py`.

## Decision

`expert-demos` files (`teacher_batch_<worker>_<k>.pt`, 51,200 transitions each) are written in a compact
form, `DML_DEMO_FORMAT=compact-f16` (the wrapper's default):

- the point cloud's 3 type channels become one code per transition: standard, no contact (the 128 touch
  points are copies of camera point 0, type included), or all zero (each env's first recorded step); a
  transition that fits none keeps its full float32 cloud;
- xyz as float16; points with a coordinate exactly at `-palm_center_offset`'s (FPS padding, which BC
  finds by exact equality) are stored exactly;
- observation, actions and sigmas stay float32.

Every file is decoded and compared with the original before it is written. BC reads both formats, and
only `teacher_batch_*.pt` files.

BC's padded-point replacement matches **per coordinate**: upstream's loop replaces a point when any one
coordinate equals the offset's. From the commit after `3b7f015`, any point with such a coordinate is stored
exactly, and `check` compares the per-coordinate matches. No offset coordinate is representable in
float16, so decoding never creates a match. `expert-demos-v1` was started with the earlier version, which
kept only whole-point matches exact: a float32 coordinate that equalled an offset coordinate by chance
(roughly 1 in 10⁷ coordinates; not counted) is not replaced by BC there. The effect is negligible. BC's per-sample loop is batched (`replace_padding`, tested against
the released loop).

## Why

On the dry run's file (run `20261121-005904-collect_expert-demos-dryrun`, `expert-v2`, 51,200
transitions):

| Format | Bytes per transition | 5.12 M transitions | xyz error |
| --- | --- | --- | --- |
| upstream (float32 tuple) | 20,928 | 107 GB | — |
| `compact-f32` | 11,233 | 57.5 GB | none |
| `compact-f16` | 6,385 | 32.7 GB | max 0.06 mm, mean 0.008 mm (dry run) |

- In the dry run coordinates lay within ±0.24 m of the palm (error at most 0.06 mm); over all of
  `expert-demos-v1` they reach 0.45 m (y), where float16's error is at most 0.12 mm. The camera's
  depth noise (0.6% of depth, about 3 mm) and the touch box (3 mm thick) are far coarser.
- Loading costs about the same: 0.27–0.29 s per file against upstream's 0.22 s.
- The 3,602 no-contact and 256 all-zero transitions of the dry run were all recognized; none was raw.

## Alternatives rejected

- **`compact-f32`:** lossless, but 1.8 times the size; one environment variable away if wanted.
- **int16 fixed point:** finer than float16 inside a set range, but upstream's crop allows camera points
  up to 10 m away; float16 degrades gracefully instead of clipping.
- **zlib on top:** random sample positions barely compress; not worth the CPU time.
- **Fewer transitions (2.56 M):** the user's fallback if the full size would not fit; with this format and
  the 200 GB machine it fits.
