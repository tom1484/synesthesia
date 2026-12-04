# Label-Swap Experiments

Status: **approved by the user 2026-12-03** ("Go with all Tiers with 2 4090 machine at full speed"; credit
about $40). Questions: [[project/Paper Plan]] 2 and 3. Why: [[project/Results Inspection Report]] (A, C, Exp 2,
Exp 3) and the midpoint report's section 6.

## The question and the gap

- On depth labels, the RGB students match the depth policy, and neither pretraining nor `act-3d` changes
  turns. A frozen random ViT does as well as a pretrained one.
- On expert labels, pretraining helps: E5 − E1 = +1.08 turns on all shapes, +0.55 held-out (3 seeds).
- **Hypothesis:** the depth policy is too easy a target; pretraining pays off when the target needs more
  from vision.
- **Not yet testable:** the two label sets were recorded on different states (the depth policy drove
  `paired-data-v1`; the expert drove `paired-expert-v1`), so #5 − #1 against E5 − E1 changes the target
  and the states together. Expert labels also lack `enc-dino`, frozen encoders and `act-3d`.

## Design

One recording with both labels on the same frames: `paired-expert-v2`. The expert drives exactly as in
`paired-expert-v1` (256 envs, 2,500 frames, sampled actions, point clouds stored). Each frame stores
the expert's mean action (`action`), the depth policy's mean action (`depth_action`, new) and the
summary. Its held-out counterpart is `paired-expert-heldout-v2` (80 frames). Training picks the labels
with `policy.label_field=action|depth_action`.

Every cell: 3 seeds, 20 epochs, `best.pth` (lowest val BC), summary weight 0.3. Each policy gets two
500-episode evaluations (all shapes, and held-out only, the main metric), seed 0, mean actions.

Run names: `x2e` = expert labels on v2, `x2d` = depth labels on v2.

| Tier | Cells | Runs | What it answers |
| --- | --- | --- | --- |
| 1 | {none, `enc-dino`, `enc-dino-da`} fine-tuned, `act` × {x2e, x2d} | 18 | Does the pretraining gain depend on the target (interaction on the same states)? Is the depth-aware part needed (`enc-dino-da` − `enc-dino` on x2e)? Replicates E1/E5 (6.07 / 6.62 held-out). |
| 2 | {random, `enc-dino`, `enc-dino-da`} frozen, `act` × {x2e, x2d} | 18 | Do the pretrained features themselves carry what the harder target needs, or is it initialization? |
| 3 | {none, `enc-dino-da`} fine-tuned, `act-3d`, x2e | 6 | Does the depth policy's summary help a student that copies the expert? (Paper Plan Q2: do the sources combine?) |

**Readouts:** held-out-only turns (main); all-shape turns; held-out BC by epoch (open-loop, much less
noisy than closed loop; E1 ends at 2.53–2.65, E5 at 1.95–2.01).

**Decision rules** (held-out-only turns, 3 seeds; a cell mean's SE ≈ 0.07, a gain's ≈ 0.10, an
interaction's ≈ 0.14):
- Interaction (gain on x2e − gain on x2d) ≥ 0.4: the target decides whether pretraining helps.
- Gains equal on both label sets (both positive): the expert-driven states decide, not the target.
- `enc-dino-da` − `enc-dino` on x2e ≥ 0.3: the depth-aware part matters; otherwise DINOv2 alone suffices.
- Frozen `enc-dino-da` − frozen random on x2e ≥ 0.3 while equal on x2d: the features carry it.

## Machine and schedule

One 2× RTX 4090 instance (`lx`, EPYC 9654P, 377 GB RAM so the dataset sits in page cache; $1.07/hr).
Isaac Gym jobs (recording, evaluations) run on GPU 0 only. Trainings are plain PyTorch:
`CUDA_VISIBLE_DEVICES` pins two training streams to GPU 1 and two to GPU 0, which also runs one
evaluation stream (GPU memory rule: at most 1 simulator + 2 trainings per GPU).

1. Code (`depth_action`, `policy.label_field`) and tests; smoke: a tiny expert-label recording and a
   one-epoch training on its depth labels.
2. Record v2 and held-out v2 side by side on GPU 0 (about 3 h); push both to GCS.
3. Four training queues (Tier 1 first, then 3, then 2); one evaluation queue that waits for each
   training to end.
4. Push every run; destroy the instance after checking GCS (user's OK).

## Cost

| Item | GPU time | Cost at $1.07/hr |
| --- | --- | --- |
| Recording (both GPUs rented, one recording) | about 3 h | about $3.20 |
| 42 trainings + 84 evaluations | about 14 h | about $15 |
| Smoke tests, uploads, slack | about 2 h | about $2 |
| **Total** | **about 19 h** | **about $20** |

## Progress

- 2026-12-03: approved; `lx` launched (Vast 63936908, offer 62792280).
- 19:05 UTC: tests 135 passed, 5 skipped. Smoke: a 128-sample expert-driven recording stores `depth_action`
  (median per-dimension correlation 0.97 with the expert's action; mean |difference| 0.12 against a mean
  |action| of 0.69); a one-epoch training on GPU 1 reads it. Queues started: `rec` and `rech` (recording at
  372 env-steps/s, against 240 for v1 on a shared machine), `t0a`, `t0b`, `t1a`, `t1b` (job files
  `/workspace/runtime/lx/*.jobs`, made by a script that assigns trainings to the stream free first),
  `ev` (each evaluation waits for its training with `dml/wrappers/after.sh`).
- 21:07 UTC (16:07 EST): recording done in 2 h (`paired-expert-v2`: 640,000 frames, 12 training shapes;
  `paired-expert-heldout-v2`: 20,480 frames, 4 held-out shapes; held-out pushed, v2 pushing). `depth_action`
  is finite and non-zero on every sampled frame. Agreement with the expert's action: median per-dimension
  correlation 0.973 and mean |difference| 0.126 on training shapes; 0.912 and 0.204 on held-out shapes (the
  two labels part most on new shapes; see [[plans/Analysis of Unexpected Results]] R5). The first four
  trainings (Tier 1, seed 0) run on both GPUs and log the right label field.
- 2026-12-04 00:15 UTC: **evaluations are 2.6× slower than planned** when they share GPU 0 with two
  trainings (2,186 s for one held-out eval against 834 s before), so one eval stream would have needed about
  50 h. Isaac Gym cannot run on GPU 1 on this machine (with `sim_device=cuda:1` upstream indexes tensors on
  `cuda:0`; with `CUDA_VISIBLE_DEVICES=1` PhysX fails with "invalid device ordinal"). Rebalanced: GPU 1 runs
  four training streams (`s1a`–`s1d`), GPU 0 two evaluation streams (now `e0c`, `e0d`, which also carry the
  analysis evals); the old queue runners were stopped and their five in-flight runs finished and uploaded
  by `adopt` jobs. New estimate: everything (with G1–G3) ends about 26 h after 00:15 UTC Dec 4.
- 00:44–00:51 UTC: **9 trainings failed with CUDA out of memory** (my error in the rebalance: the seed-1
  `none` trainings ran on GPU 1 and the seed-0 `enc-dino-da` ones on GPU 0, not the reverse, so the new GPU-1
  streams `s1a`/`s1b` were gated on the wrong runs and started a fifth and sixth training on GPU 1). Stopped
  `s1a`/`s1b`; moved the 11 failed or stopped runs to `/workspace/failed/` (the failed ones are also in GCS
  `experiments/` with exit code 1: ignore them); requeued all 16 of their trainings as `s1a2`/`s1b2`, gated on
  the seed-1 `none` trainings. No result was lost; the cost is about 45 minutes of two training streams.
- 2026-12-04 22:02 UTC (17:02 EST): `lx` stopped itself (final-stop: every queue ended), 4–5 h earlier
  than estimated because the G1/G2 evaluations need no camera rendering (about 5 min each). All 176 queued
  runs plus the 12 earlier Tier 1 runs are in GCS with exit code 0 (latest run per name), and all 56
  trainings have `checkpoints/best.pth` there. Watcher: no failed job after the OOM incident.

## Results

500-episode evaluations, seed 0, mean actions; held-out = the 4 held-out shapes only (the main metric), all =
all 16 shapes. Turns, mean over 3 seeds ± seed SE. Episode noise alone gives each cell mean an SE of about
0.11 (not the 0.07 planned), each gain about 0.16, each interaction about 0.23. `none` is the same ViT-tiny
from random initialization, fine-tuned; `random-frozen` is that ViT left at its random weights.

| Encoder | Held-out x2e | Held-out x2d | All x2e | All x2d | Held-out BC x2e / x2d (final) |
| --- | --- | --- | --- | --- | --- |
| fine-tuned from random (`none`) | 6.13 ± 0.10 | 6.51 ± 0.14 | 7.47 ± 0.01 | 7.65 ± 0.05 | 2.53 / 0.30 |
| fine-tuned `enc-dino` | 6.95 ± 0.06 | 6.78 ± 0.06 | 8.48 ± 0.21 | 8.18 ± 0.05 | 2.09 / 0.27 |
| fine-tuned `enc-dino-da` | 6.80 ± 0.12 | 6.80 ± 0.06 | 8.30 ± 0.17 | 8.03 ± 0.06 | 2.02 / 0.26 |
| frozen random | 6.90 ± 0.05 | 6.56 ± 0.10 | 7.92 ± 0.13 | 7.34 ± 0.08 | 1.70 / 0.23 |
| frozen `enc-dino` | 6.88 ± 0.06 | 6.51 ± 0.07 | 8.02 ± 0.10 | 7.57 ± 0.06 | 1.70 / 0.24 |
| frozen `enc-dino-da` | 6.98 ± 0.12 | 6.58 ± 0.13 | 7.95 ± 0.01 | 7.38 ± 0.09 | 1.72 / 0.23 |
| `none`, `act-3d` | 5.96 ± 0.25 | | 7.19 ± 0.10 | | 2.54 / |
| `enc-dino-da`, `act-3d` | 6.90 ± 0.12 | | 8.32 ± 0.15 | | 2.03 / |
| blind (G1) | 4.11 ± 0.23 | 3.75 ± 0.05 | 4.28 ± 0.09 | 4.21 ± 0.05 | 1.23 / 0.21 |

Val BC (training shapes): x2e 0.109–0.130, x2d 0.042–0.046. CRR tables and per-run numbers:
`metrics.json` of each `h_`/`eval_` run in GCS.

**Decision rules** (held-out turns; ± seed SE):
- **Interaction ≥ 0.4: mostly met.** Pretraining gain over `none` on x2e / x2d: `enc-dino` +0.82 / +0.27
  (interaction +0.55 ± 0.19), `enc-dino-da` +0.67 / +0.30 (+0.37 ± 0.22). On all shapes +0.48 and +0.46.
  Same states, so the target, not the states, makes most of the difference. E1/E5 replicate (6.13 / 6.80
  here against 6.07 / 6.62).
- **Gains on x2d are small but positive** (+0.27 / +0.30 held-out, +0.53 / +0.38 all), where on the depth
  policy's own states (v1) they were about zero: the expert-driven states add a smaller part.
- **`enc-dino-da` − `enc-dino` on x2e: −0.15 ± 0.14** (< 0.3): the depth-aware part does not matter;
  DINOv2 distillation alone suffices.
- **Frozen `enc-dino-da` − frozen random on x2e: +0.08 ± 0.13** (< 0.3; x2d +0.02): **the pretrained
  features do not carry the gain.**
- **Tier 3, `act-3d` − `act` on x2e: `none` −0.17 ± 0.27, `enc-dino-da` +0.10 ± 0.17** (all shapes −0.27,
  +0.02): the depth policy's summary as an extra target does not help a student copy the expert (Paper Plan
  Q2: the two sources do not combine this way).

**What the gain is: protection from overfitting the training shapes.** On held-out shapes with expert
labels, every encoder reaches 6.8–7.0 turns except one: fine-tuning from random initialization (6.13). A
frozen random ViT does as well as any pretrained encoder, frozen or fine-tuned. The held-out BC column
tracks it: fine-tuning from random ends at 2.53, fine-tuned pretrained encoders at 2.02–2.09, frozen ones at
1.70. On expert labels the held-out BC of every full run is lowest after 1–3 epochs (1.2–1.4) and rises
for the rest of training while val BC keeps falling, and `best.pth` (lowest val BC) picks a late epoch. On
depth labels held-out BC falls the whole way (no overfitting): the depth policy acts on a camera view, joints
and touch as the student does, while the expert acts on privileged state, so a student fitting the expert
closely learns shape-specific shortcuts. Pretrained initialization or freezing limits that. On all shapes (mostly training
shapes) fine-tuning from a pretrained encoder does add +0.3–0.6 over frozen encoders, while frozen pretrained
≈ frozen random (8.02 / 7.95 vs 7.92): pretraining helps the student fit the training shapes, not generalize.

Also: students copying the depth policy on the expert's states reach 8.03–8.18 turns on all shapes with
pretrained encoders, above the depth policy itself (7.83) and the v1 students on its own states (CRR 875 vs
814 for `enc-dino-da`, about 3 SE; `none` 833 vs 820, within noise): the expert's states are better training data for the same labels.
G3 (data efficiency, same runs' encoders) is in [[plans/Analysis of Unexpected Results]].
