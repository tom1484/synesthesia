# Encoder pilot (DINOv2 and CLIP)

`enc-pilot-dino-clip`: Theia-style pretraining that copies DINOv2 + CLIP into a from-scratch ViT-Tiny,
on the pilot images `pretrain-images-pilot`. It was a **pipeline check**, run before the plan was
settled. CLIP is not part of [[project/Paper Plan]], and the pilot images differ from the planned ones
(random link colors, random viewpoints only, `expert-smoke` driving). So only the lessons carry over,
not the numbers ([[decisions/0009 Plan follows the paper plan]]). Old labels, kept in run IDs and
config names: V5 for the encoder, D2p for the images. Method: [[papers/Theia]]. The planned encoders
are step 7 of [[experiments/Experiment Plan]].

## Design

| Part | Setting | Where |
| --- | --- | --- |
| Images | `pretrain-images-pilot`, `datasets/axis-x-img-pilot`: 25,600 renders, 224 × 224, random viewpoints, `expert-smoke` driving | `dml/cfg/exp/D2p.yaml`, `dml/cfg/cameras/pretrain_random.yaml` |
| Split | `c-pilot` (the object split since 2026-10-31, [[decisions/0008 Hold out one shape per family]]): 4 held-out shapes (test 6,500), val 5% of training trajectories (933), train 18,167 | `dml/cfg/splits/c_pilot.yaml` |
| Teachers | `facebook/dinov2-large`, `openai/clip-vit-large-patch14`; last hidden state, 16 × 16 × 1024 each, same unresized image | `dml/teachers/` |
| Student | ViT-Tiny/16 (5.52 M), random init | `dml/encoders/vit.py` |
| Translators | Theia `lconv`, hidden 192 | `dml/encoders/translators.py` |
| Loss | 0.9 cos + 0.1 smooth-L1 on per-channel normalized targets | `dml/losses/distill.py` |
| Optimizer | AdamW, lr 2e-3 × 128 / 512 = 5e-4, wd 0.01, 10% linear warmup then constant, bf16 autocast | `dml/stages/train_encoder.py` |
| Length | 100 epochs, batch 128 | `dml/cfg/config.yaml` `distill` |

**What counts as a result:** nothing. The pilot images come from a barely trained driving policy, so
this run checks the pipeline. It is also a first look at whether the student can match the teachers on
held-out shapes (test loss compared with val loss).

## Runs

| Run | What | Outcome |
| --- | --- | --- |
| `20261029-025350-D2p-collect-w0` | record the pilot images (256 envs × 100 frames, every 8 steps) | done in 381 s, about 600 env-steps/s on an RTX 3060; dataset pushed and verified (3.86 GB) |
| `20261029-030640-V5-extract` | DINOv2 and CLIP caches, float32 compute with TF32 | done in 21 min (about 40 images/s per teacher); caches `axis-x-img-pilot.dinov2-l14` and `.clip-l14`, 13 GB each |
| `20261029-032748-V5-enc-vitt-s0` | ViT-Tiny distillation, 100 epochs | done 2026-10-29 in 93 min, exit 0; final val main 0.283, test main 0.286; best val 0.2825 at epoch 65 (`best.pth`). Checkpoints, TensorBoard, log and `metrics.json` in GCS |
| `20261030-011801-V5-enc-vitt-s0` | the same run again (same config, seed and caches), logged to W&B | done 2026-10-30 in 101 min, exit 0; every logged number identical to the run above (see Repeat). In GCS like the first; curves on W&B: [dml-final/20261030-011801-V5-enc-vitt-s0](https://wandb.ai/cchen3011-georgia-institute-of-technology/dml-final/runs/20261030-011801-V5-enc-vitt-s0) |
| `20261030-040609-V5-enc-vitt-s1` | seed 1, otherwise the same | done 2026-10-30 in 97 min, exit 0; val main 0.284, test 0.287 (see Seeds). In GCS; [W&B](https://wandb.ai/cchen3011-georgia-institute-of-technology/dml-final/runs/20261030-040609-V5-enc-vitt-s1) |
| `20261030-054453-V5-enc-vitt-s2` | seed 2, otherwise the same | done 2026-10-30 in 97 min, exit 0; val main 0.284, test 0.287. In GCS; [W&B](https://wandb.ai/cchen3011-georgia-institute-of-technology/dml-final/runs/20261030-054453-V5-enc-vitt-s2) |

## Results (run `20261029-032748-V5-enc-vitt-s0`)

Losses are distances (lower is better): `main` = 0.9 · (1 − cos) + 0.1 · smooth-L1, on normalized targets.

| Split | main | cos | smooth-L1 | cos, DINOv2 | cos, CLIP |
| --- | --- | --- | --- | --- | --- |
| val (training objects, held-out trajectories) | 0.283 | 0.290 | 0.223 | 0.230 | 0.350 |
| test (4 held-out shapes) | 0.286 | 0.293 | 0.225 | 0.236 | 0.350 |
| train (last logged batches) | about 0.23 | about 0.235 | about 0.19 | | |

- **Curve:** val main 0.688 after epoch 1, 0.365 at 10, 0.316 at 20, 0.296 at 30, 0.284 at 50, then
  flat within ±0.001 to epoch 100. Training loss kept falling, so a train–val gap of about 0.05 opened
  while val stood still. On these 18k images val stops improving at about epoch 50; more images (the planned
  `pretrain-images`), not more epochs, is the next lever.
- **Best epoch:** 65, at 0.28248. Epoch 84 (0.28251) and 81 (0.28258) are within 0.0001 of it; the
  4-decimal log can't separate them, W&B's full-precision history of the repeat does.
- **Held-out shapes cost almost nothing:** test is slightly below val for the first seven epochs, then
  above it by a gap that grows to 0.003 at epoch 100 (W&B's full-precision history; all three seeds
  agree, see Seeds). That is weak evidence: the object covers a small part of each frame, so the token-averaged loss is dominated by the
  hand, arm and background, which are the same in both splits. Probes on object geometry, not this
  loss, should judge object generalization.
- **CLIP is harder to match than DINOv2:** cos distance 0.35 against 0.23, on both splits.
- **The pipeline works end to end:** recording, caches, distillation, checkpoints and upload. The
  encoder (`checkpoints/encoder.pth`, 22 MB) is not promoted to `pretrained/`: it comes from the pilot
  data and split, and no downstream stage consumes it yet.

## Repeat (run `20261030-011801-V5-enc-vitt-s0`)

The first run again, on the same instance and caches, to watch it on W&B (2026-10-30).

- **Deterministic:** the numbers are identical, not close: all 100 epochs of val and test losses and
  all 282 training-loss points (every 50 steps) as logged, to 4 decimals, and all 22 metrics in
  `metrics.json` to full float precision. On this setup (one RTX 3060, the same image, seed 0) the training is bit-for-bit
  reproducible, so repeating a run with the same seed measures nothing; seed variance needs other seeds.
- **Throughput:** 355 images/s on average against 371. The first epoch took 145 s against about
  56 s, because the instance had been restarted and the caches were read from disk rather than from
  the page cache. Epochs 2–100 took 59.4 s each on average. The run took 101 min in all.

## Seeds (runs `…-s0` repeat, `…-s1`, `…-s2`)

Seeds 0, 1 and 2 on the same instance, images, split and caches (2026-10-30). The seed sets only the
student's initialization and the data order; the split has its own fixed seed, so val and test are the
same images in every run. Numbers are final (epoch 100) from `metrics.json`; best epochs from W&B's
full-precision history, which matches `best_val_main` in every run.

| Metric | s0 | s1 | s2 | mean ± sd | range |
| --- | --- | --- | --- | --- | --- |
| val main | 0.28334 | 0.28403 | 0.28435 | 0.2839 ± 0.0005 | 0.0010 |
| test main | 0.28611 | 0.28665 | 0.28715 | 0.2866 ± 0.0005 | 0.0010 |
| val cos, DINOv2 | 0.23008 | 0.23024 | 0.23040 | 0.2302 ± 0.0002 | 0.0003 |
| val cos, CLIP | 0.34999 | 0.35125 | 0.35176 | 0.3510 ± 0.0009 | 0.0018 |
| test cos, DINOv2 | 0.23556 | 0.23527 | 0.23598 | 0.2356 ± 0.0004 | 0.0007 |
| test cos, CLIP | 0.35014 | 0.35157 | 0.35188 | 0.3512 ± 0.0009 | 0.0017 |
| best val main (epoch) | 0.28248 (65) | 0.28295 (81) | 0.28341 (67) | 0.2830 ± 0.0005 | 0.0009 |

- **Seed spread is small:** final val main varies by 0.001 across seeds (sd 0.0005). With three seeds
  the sd is a rough estimate, but on this loss and data a difference between recipes under about 0.002
  can't be told from seed noise with one run each.
- **The test–val gap holds in every seed:** 0.0028, 0.0026 and 0.0028 at epoch 100, about five times the
  seed sd, and test rises above val at epoch 8 or 9 in each. The gap is real but small, with the
  caveat in Results: the loss is dominated by the hand, arm and background.
- **CLIP carries most of the seed spread:** its cos distance varies 0.0018 across seeds against
  0.0003 for DINOv2 on val.
- **The best epoch is noise:** 65, 81 and 67. Within a run, val main over epochs 51–100 moves with an sd
  of 0.0003–0.0004, about the size of the seed spread, and the best epoch beats the last by
  0.0009–0.0011. On this loss, `encoder.pth` (the last epoch's encoder) loses nothing that
  matters against `best.pth`.
- **Seeds differ most early:** val main ranges 0.017 across seeds at epoch 5 and 0.012 at epoch 10, then
  0.003 at epoch 20 and 0.0007–0.0014 at epochs 30, 50, 75 and 100.
- **Runtime:** 97 min per run, from start to exit.

## Observations during the runs

- **Caches:**
  - DINOv2 per-channel std is 0.18–5.2.
  - CLIP's is 0.38–17.9, with token values up to about 220 (its known large activations), still well
    within float16.
  - Both stats cover exactly the train split (18,167 × 256 tokens).
- **Training throughput:** 371 images/s on average on the RTX 3060 (about 56 s per epoch, 93 min in
  all).
  - The GPU idles part of the time. The data loader moves about 1.2 MB of memory-mapped features per
    image.
  - GPU work alone would allow about 550 images/s.
  - Options for the next run: more loader workers, or holding the caches in RAM when the host has the
    memory (this one has 188 GB).
