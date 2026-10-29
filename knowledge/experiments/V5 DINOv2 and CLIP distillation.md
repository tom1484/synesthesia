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
| `20261029-032748-V5-enc-vitt-s0` | ViT-Tiny distillation, 100 epochs | running; after epoch 1: val main 0.688 (cos 0.718), test main 0.687 (cos 0.716) |

## Observations so far

- **Caches:**
  - DINOv2 per-channel std is 0.18–5.2.
  - CLIP's is 0.38–17.9, with token values up to about 220 (its known large activations), still well
    within float16.
  - Both stats cover exactly the train split (18,167 × 256 tokens).
- **Training throughput:** about 375 images/s on the RTX 3060 (about 1 min per epoch), so the run
  takes about 100 min.
  - The GPU idles part of the time. The data loader moves about 1.2 MB of memory-mapped features per
    image.
  - GPU work alone would allow about 550 images/s.
  - Options for the next run: more loader workers, or holding the caches in RAM when the host has the
    memory (this one has 188 GB).
