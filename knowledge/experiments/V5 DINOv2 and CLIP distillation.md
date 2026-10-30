# V5 DINOv2 and CLIP distillation

Theia-style visual pretraining from DINOv2 + CLIP into a from-scratch ViT-Tiny. It is not one of the
proposal's recipes ([[decisions/0005 Start pretraining with DINOv2 and CLIP]]). Method:
[[papers/Theia]]. Matrix row: [[experiments/Experiment Matrix]] V5.

## Design

| Part | Setting | Where |
| --- | --- | --- |
| Images | D2p, `datasets/axis-x-img-pilot`: 25,600 renders, 224 × 224, random viewpoints, R0 smoke teacher driving | `dml/cfg/exp/D2p.yaml`, `dml/cfg/cameras/pretrain_random.yaml` |
| Split | provisional `c-pilot`: 4 held-out shapes (test 6,500), val 5% of training trajectories (933), train 18,167 | `dml/cfg/splits/c_pilot.yaml` |
| Teachers | `facebook/dinov2-large`, `openai/clip-vit-large-patch14`; last hidden state, 16 × 16 × 1024 each, same unresized image | `dml/teachers/` |
| Student | ViT-Tiny/16 (5.52 M), random init | `dml/encoders/vit.py` |
| Translators | Theia `lconv`, hidden 192 | `dml/encoders/translators.py` |
| Loss | 0.9 cos + 0.1 smooth-L1 on per-channel normalized targets | `dml/losses/distill.py` |
| Optimizer | AdamW, lr 2e-3 × 128 / 512 = 5e-4, wd 0.01, 10% linear warmup then constant, bf16 autocast | `dml/stages/train_encoder.py` |
| Length | 100 epochs, batch 128 | `dml/cfg/config.yaml` `distill` |

**What counts as a result:** nothing yet. D2p uses a barely trained driving policy and a placeholder
split, so V5 on D2p checks the pipeline. It is also a first look at whether the student can match
the teachers on held-out shapes (test loss compared with val loss).

## Runs

| Run | What | Outcome |
| --- | --- | --- |
| `20261029-025350-D2p-collect-w0` | record D2p (256 envs × 100 frames, every 8 steps) | done in 381 s, about 600 env-steps/s on an RTX 3060; dataset pushed and verified (3.86 GB) |
| `20261029-030640-V5-extract` | DINOv2 and CLIP caches, float32 compute with TF32 | done in 21 min (about 40 images/s per teacher); caches `axis-x-img-pilot.dinov2-l14` and `.clip-l14`, 13 GB each |
| `20261029-032748-V5-enc-vitt-s0` | ViT-Tiny distillation, 100 epochs | done 2026-10-29 in 93 min, exit 0; final val main 0.283, test main 0.286; best val 0.2825 at epoch 65 (`best.pth`). Checkpoints, TensorBoard, log and `metrics.json` in GCS |
| `20261030-011801-V5-enc-vitt-s0` | the same run again (same config, seed and caches), logged to W&B | done 2026-10-30 in 101 min, exit 0; every logged number identical to the run above (see Repeat). In GCS like the first; curves on W&B: [dml-final/20261030-011801-V5-enc-vitt-s0](https://wandb.ai/cchen3011-georgia-institute-of-technology/dml-final/runs/20261030-011801-V5-enc-vitt-s0) |

## Results (run `20261029-032748-V5-enc-vitt-s0`)

Losses are distances (lower is better): `main` = 0.9 · (1 − cos) + 0.1 · smooth-L1, on normalized targets.

| Split | main | cos | smooth-L1 | cos, DINOv2 | cos, CLIP |
| --- | --- | --- | --- | --- | --- |
| val (training objects, held-out trajectories) | 0.283 | 0.290 | 0.223 | 0.230 | 0.350 |
| test (4 held-out shapes) | 0.286 | 0.293 | 0.225 | 0.236 | 0.350 |
| train (last logged batches) | about 0.23 | about 0.235 | about 0.19 | | |

- **Curve:** val main 0.688 after epoch 1, 0.365 at 10, 0.316 at 20, 0.296 at 30, 0.284 at 50, then
  flat within ±0.001 to epoch 100. Training loss kept falling, so a train–val gap of about 0.05 opened
  while val stood still. On these 18k images val stops improving at about epoch 50; more images (D2),
  not more epochs, is the next lever.
- **Best epoch:** 65, at 0.28248. Epoch 84 (0.28251) and 81 (0.28258) are within 0.0001 of it; the
  4-decimal log can't separate them, W&B's full-precision history of the repeat does.
- **Held-out shapes cost almost nothing:** test is slightly below val for the first five epochs, then
  above it by a gap that grows to 0.003 at epoch 100. That is weak evidence: the object covers a small part of each frame, so the token-averaged loss is dominated by the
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
