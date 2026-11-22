# Experiment Plan

How each step behind [[project/Paper Plan]] runs: what it is for, its settings, what we expect, what it
produces, what it needs, and where it stands. The paper plan says what is compared and why; this note
says how. Names follow the paper plan's Appendix A; old labels map to them in
[[decisions/0009 Plan follows the paper plan]]. Code conventions: [[plans/Experiment Code Layout]].

**Fixed for every step:**
- **Task:** rotation about the x axis ([[decisions/0007 Rotate about the x axis]]).
- **Objects:** set `C`, 16 shapes. The 4 held-out shapes are `set_obj5_block`,
  `set_obj10_thin_block_corner`, `set_obj12_cylinder_corner` and `set_obj14_irregular_block_cross`
  ([[decisions/0008 Hold out one shape per family]]).
- **Camera:** 224 × 224 RGB at the depth camera's pose, with fixed realistic colors
  ([[decisions/0010 RGB camera at the depth camera's pose]]).
- **Scoring:** [[decisions/0011 Success and the main metric]].
- **Budget:** 10 days and under $50 from 2026-11-19, ending 2026-11-29. Paper Plan Appendix B says
  what is cut, and in which order, if costs run over.

## Steps

| # | Step | Produces | Needs | Status |
| --- | --- | --- | --- | --- |
| 1 | Check how well expert training uses the machine | settings for step 2 | — | done 2026-11-20 |
| 2 | Retrain the expert | `expert-v2` | 1 | done 2026-11-21: epoch 12,000 of run `20261120-082510-train_expert-v2_s0`, CRR 1112 (stopped early) |
| 3 | Measure the RGB camera's cost | recording speed and size | — | measured; point-cloud mode too slow, vectorizing |
| 4 | Record the expert's demonstrations | `expert-demos` | 2 | done 2026-11-21: `expert-demos-v1`, 5.12 M transitions, compact-f16, 32.7 GB (on `rec` and in GCS) |
| 5 | Train the depth policy | `depth-policy` | 4 | done 2026-11-21: `pretrained/depth-policy-v1` = BC iteration 5,000, CRR 853 ([[experiments/Depth policy]]) |
| 6 | Record pretraining images and vision-model features | `pretrain-images` + feature caches | 2, 3 | running on `x4090` (`pretrain-images-v1`, 100 k) |
| 7 | Pretrain the encoders | `enc-dino`, `enc-dino-da`, `enc-dino-da-vits` | 6 | not started |
| 8 | Record paired data | `paired-data` | 3, 5 | done 2026-11-22: `paired-data-v1` (640 k, training shapes) and `paired-data-heldout-v1` (20 k), with point clouds, in GCS |
| 9 | Train the RGB policies | 26 policies | 7, 8 | not started |
| 10 | Evaluate and analyze | the paper's tables and figures | 5, 9 | not started |

The code for steps 3–10 (camera, color, object-selection patch, policy training, the 3D-summary loss,
probes) can be written while step 2 trains. **Nothing that needs `expert-v2` starts before it
finishes.**

### 1. Check how well expert training uses the machine

- **Purpose:** cut the expert's 33 hours. Find out whether the CPU and GPU are both busy, and whether
  more parallel simulation or a different GPU would finish sooner for the same money.
- **What we know** ([[experiments/Expert]], Profile):
  - `expert-v1` ran at about 22,500 simulation steps/s with 8,192 parallel environments on an RTX
    3090. The GPU was 92% busy and physics took 79% of the main thread.
  - Simulation runs on the GPU, but Python drives it from one CPU core.
- **To check:**
  - CPU use per core and GPU use in the stored runs;
  - throughput at 16,384 environments (GPU memory was 8.4 of 24 GB);
  - throughput on a faster GPU (RTX 4090) against its price;
  - whether the PPO settings (minibatch size, epochs per update) scale with more environments, and
    whether the expert needs all 20,100 updates.
- **Expected:** a GPU-bound run, so the gains come from a faster GPU, more environments, or stopping
  earlier, not from more CPU cores.
- **Done when:** step 2's settings, its GPU and its estimated hours and cost are chosen and recorded.
- **Result (2026-11-20, [[experiments/Expert]], Compute check):**
  - The CPU is not the limit: the process uses about 1.5 cores, and the main thread waits on the GPU
    80% of the time.
  - The GPU's physics is the limit and grows with the number of environments: 16,384 and 24,576
    environments run only 6–10% more steps per second than 8,192, so they don't finish sooner.
  - An RTX 4090 runs 28,100 steps/s, 1.25 times `expert-v1`'s 3090: about 26 h and $11.70 for the
    full length, against 32.5 h and $8.40. Rented 3090s vary by 1.6 times (power cap, PCIe link).
  - **Chosen for step 2:** a 4090 at 8,192 environments and upstream's PPO settings, with
    checkpoints evaluated during training and an early stop once turns per episode stop improving.

### 2. Retrain the expert (`expert-v2`)

- **Purpose:** an expert that keeps rotating for the whole 50 s episode, so its demonstrations show
  many turns. `expert-v1` fails after about two turns.
- **Cause found in `expert-v1`:** every training episode starts at the same orientation, and the policy
  reads the object's orientation as a quaternion. After two turns the quaternion returns to its start
  value, and the policy stalls there ([[experiments/Expert]], Per-step diagnostic).
- **What the paper does** (checked 2026-11-20): its teacher's input, as listed in §IV-C1, has the
  object's position and velocities but not its orientation. The released code adds the quaternion.
- **Fix:** `task.env.hideObjectRot=True` removes the quaternion from the actor's input, as in the
  paper; `task.env.initRotXRandom=True` adds random start angles about x.
- **Fix test (2026-11-20, [[experiments/Expert]], Fix test):** after 1,300 epochs, hiding the
  quaternion gives 4.66 turns per episode, CRR 512 and 38.5 s survival, against `expert-v1`'s 0.96
  turns at the same epoch (1.77 after all 20,100). Adding random starts did worse (3.35 turns).
  **Chosen: `hideObjectRot=True` alone.**
- **Settings:** upstream's `scripts/teacher_axis.sh` with the reset patch and the chosen fix, on all 16
  shapes; an RTX 4090 at 8,192 environments (about 26 h for 20,100 epochs), stopped early if
  checkpoint evaluations plateau. The paper's evaluation is run on the result.
- **Expected:** episodes last most of the 50 s, with many turns. The reward approaches the paper's
  985.9 per episode (`expert-v1`: 208).
- **Produces:** `pretrained/expert-v2`.
- **Result (2026-11-21, [[experiments/Expert]]):** stopped at epoch 12,081 by the user; epoch 12,000
  promoted. CRR 1112.4, TTF 44.8 s, 10.2 turns per episode (held-out shapes 9.2).

### 3. Measure the RGB camera's cost

- **Purpose:** know the recording speed and storage per step before sizing steps 6 and 8.
- **Settings:**
  - the 224 × 224 RGB camera at the depth camera's pose;
  - fixed colors;
  - the point-cloud observations on, as step 8 needs them;
  - a few environment counts, for example 64, 256 and 1,024.
- **Measures:** simulation steps per second, GPU memory, bytes per step uncompressed and compressed,
  and the time to write to disk.
- **Expected:** rendering, and upstream's per-environment point-cloud loop, slow recording well below
  training speed. The numbers decide the dataset sizes and the number of environments.
- **Can run with `expert-v1` driving,** since it only measures speed.
- **Result (2026-11-20, `dml.stages.camera_cost`, RTX 3090 with i7-12700KF; env-steps/s):**

  | Mode | Envs | Steps only | Capturing every step |
  | --- | --- | --- | --- |
  | point clouds on (`task=axis_x_pc`) | 64 | 134 | 135 |
  | point clouds on | 256 | 175 (no camera); 160 | 159 |
  | no point clouds (`task=axis_x`) | 256 | 1,957 | 930 |
  | no point clouds | 1,024 | 5,866 (5,901 no camera) | 1,184 |

  - RGB is 150 KB raw per frame, about 23 KB with zlib, 20 KB as JPEG q95.
  - The point cloud is 19.4 KB in float32.
  - Upstream's per-env point-cloud loop is the bottleneck; it is being vectorized before steps 4 and 8.
- **After vectorizing (2026-11-21, `b4090`: RTX 4090 with Ryzen 9 9950X3D; `driver=expert_v2`;
  [[decisions/0015 Vectorized point cloud reproduces Open3D's fixed triangles]]):**

  | Point clouds on (`task=axis_x_pc`) | Envs | Steps only | Capturing every step | Run |
  | --- | --- | --- | --- | --- |
  | upstream loop, no camera | 256 | 197.5 | — | `20261121-000948-cost_pc_n256_nocam_loop` |
  | vectorized, no camera | 256 | 1,346.6 | — | `20261121-002557-cost_pc_n256_nocam_vec2` |
  | vectorized | 256 | 844.1 | 827.8 | `20261121-002638-cost_pc_n256_cam_vec2` |
  | vectorized | 1,024 | 948.3 | 942.1 | `20261121-002750-cost_pc_n1024_cam_vec2` |

  - 6.8 times faster without the RGB camera. The paper's 5.12 M demonstrations (step 4, no RGB
    camera) take about 1.1 h on `b4090`; the same number of paired steps with the camera about 1.5 h
    at 1,024 envs.
  - Rendering now limits the camera runs: 4 times the envs give 1.14 times the speed.
  - GPU memory at 1,024 envs with the camera: 11.6 GB.

### 4. Record the expert's demonstrations (`expert-demos`)

- **Purpose:** training data for the depth policy.
- **Settings:**
  - `expert-v2` drives on the 12 training shapes; this needs the object-selection patch;
  - upstream's `collect` with the `multi-modality-plus` point cloud (512 camera, 168 hand and 128 touch
    points);
  - stored with the touch and joint readings and the expert's actions.
- **Expected:** a dataset the size Robot Synesthesia's BC trainer uses, set after step 3's
  measurements.
- **Result (2026-11-21):** `expert-demos-v1`, 100 files of 51,200 = 5,120,000 transitions, on the 12
  training shapes, recorded on `rec` by two workers in 1 h 48 min (runs
  `20261121-012749-collect_expert-demos-v1_w0`, `20261121-012755-collect_expert-demos-v1_w1`, commit
  `3b7f015`). Compact format ([[decisions/0016 Compact demonstration files]]), 32.7 GB; every file decoded
  and checked: 6.0% no-contact transitions, 512 all-zero first steps, no non-finite values.
  `MANIFEST.json` beside the files; pushed to `datasets/expert-demos-v1`. The expert's episode reward
  while recording (sampled actions): about 1,030–1,190 over 420–480 steps.

### 5. Train the depth policy (`depth-policy`)

- **Purpose:** the reference that every RGB policy is measured against. It is also the source of the
  3D summary that the `act-3d` policies copy.
- **Settings:**
  - the paper's PointNet (6 → 64 → 256, maximum over points) and its 512 → 256 → 256 action network;
  - upstream's BC trainer on `expert-demos`.
- **Evaluation:** the paper's protocol on held-out and training shapes, as for every policy.
- **Expected:** close to the expert on training shapes, with some drop on held-out shapes.
- **Risk:** upstream's code only copies recorded actions; the paper also used correction rounds. If
  the policy is too weak, report it as is and say so; correction rounds are out of scope
  ([[decisions/0009 Plan follows the paper plan]]).

### 6. Record pretraining images and vision-model features (`pretrain-images`)

- **Purpose:** the images that teach the encoders what this scene looks like.
- **Settings:**
  - `expert-v2` drives;
  - half the images come from the policy camera's pose, half from random viewpoints around the hand
    (0.30–0.50 m away, ±90° around x, 15–70° up, 55° field of view);
  - training shapes for training, held-out shapes for the encoder checks only;
  - target about 100,000 images.
- **Features:** cached once per image with `python-feat`:
  - DINOv2 large (`facebook/dinov2-large`);
  - Depth Anything V2 large.
- **Expected:** the pilot's encoder stopped improving at 18,000 images, so more images help more than
  longer training ([[experiments/Encoder pilot (DINOv2 and CLIP)]]).

### 7. Pretrain the encoders

- **Purpose:** the encoders compared in Experiments 2, 3 and 5.
- **Settings:** the pilot's recipe ([[papers/Theia]]):
  - ViT-Tiny/16 at 224 × 224;
  - one translator per vision model;
  - loss 0.9 × cosine distance + 0.1 × smooth L1 on normalized features;
  - AdamW at 5e-4, batch 128, 100 epochs (fewer if validation flattens earlier).
- **Encoders:**

  | Name | Copies | Notes |
  | --- | --- | --- |
  | `enc-none` | nothing | random weights; trained only inside the policy |
  | `enc-random-frozen` | nothing | random weights, frozen (Experiment 3 control) |
  | `enc-dino` | DINOv2 | |
  | `enc-dino-da` | DINOv2 + Depth Anything | |
  | `enc-dino-da-vits` | DINOv2 + Depth Anything, ViT-Small (22 M) | Experiment 5 |

- **Checks:** feature-matching loss on held-out shapes, and probes for object position and orientation.
- **Expected:** both pretrained encoders beat random weights on the probes. The policies decide which
  encoder is better.

### 8. Record paired data (`paired-data`)

- **Purpose:** the training data for every RGB policy, showing each moment through both kinds of input.
- **Settings:**
  - `depth-policy` drives on the training shapes;
  - each step stores the RGB image (with camera parameters), the 808-point cloud, the touch and joint
    readings, and the depth policy's action and 256-number 3D summary;
  - the depth policy's tactile points are sampled at random each step, so its 3D summary is stored as
    recorded, not recomputed.
- **Size:** as large as step 3's measurements and the disk allow.
- **Result (2026-11-22):** `paired-data-v1`: 640,000 samples (256 envs × 2,500 frames, one every 8
  steps), training shapes, `expert-v2`'s action noise ([[decisions/0017 Starting policy table, recording noise and a matched-budget depth control]]),
  point clouds stored; 104 GB; split 608,782 train / 31,218 val. Run
  `20261122-001039-collect_paired-data-v1` recorded everything, then crashed reading it back for the
  split (open-file limit, 625 shards); `splits.json` was written afterwards with the same functions, and
  the reader is fixed (`39f638a`). `paired-data-heldout-v1`: 20,480 samples on the 4 held-out shapes
  (`20261122-030554-…`). Both pushed to GCS and checked file for file.
- **Measured (2026-11-21, `x4090`: RTX 4090, EPYC 7402P):**
  - Recording (`20261121-232120-collect_paired-timing`, 256 envs, a frame every 8 steps, training
    shapes): 484 env-steps/s with the RGB camera, the point cloud and the depth policy, so about 60
    samples/s; 3.0 GB per 20,480 samples (~150 KB each, raw uint8 images).
  - **The depth policy's sigma is 1.0 on every action** (log-std 0: BC never trains it), so "sampled
    actions" are close to random: in that recording 75% of samples come from the first 50 steps of an
    episode (median step 27; episodes about 49 steps against 36 s in evaluation). `expert-v2`'s learned
    sigma is about 1.0 on the 6 arm actions and 0.07–0.49 (median about 0.15) on the 16 hand actions.
    Paired data must be recorded with mean actions or a small fixed noise instead.

### 9. Train the RGB policies

- **Purpose:** the paper's Experiments 2, 3 and 5.
- **Network** (Paper Plan §2.4):
  - the encoder's patch features compressed to 256 numbers;
  - a fusion module that combines them with the touch and joint readings into a 256-number vector;
  - the depth policy's 512 → 256 → 256 action network.
- **Targets:**
  - `act`: the depth policy's actions;
  - `act-3d`: the actions plus cosine distance (and a small squared error) between the fused vector and
    the depth policy's 3D summary. The weight comes from a short sweep with `enc-dino` on training
    shapes, then stays fixed.
- **Runs:**

  | Experiment | Encoders | Targets | Encoder | Seeds | Policies |
  | --- | --- | --- | --- | --- | --- |
  | 2. Distillation grid | `enc-none`, `enc-dino`, `enc-dino-da` | `act`, `act-3d` | fine-tuned | 3 | 18 |
  | 3. Frozen or fine-tuned | `enc-dino`, `enc-dino-da`, `enc-random-frozen` | `act`, `act-3d` | frozen | 1 | 6 |
  | 5. Encoder size | `enc-dino-da-vits` | `act`, `act-3d` | fine-tuned | 1 | 2 |

- **Names:** for example `rgb_dino-da_act-3d` trained with seed 1 is run `train_rgb_dino-da_act-3d_s1`.
- **Starting table (2026-11-22, [[decisions/0017 Starting policy table, recording noise and a matched-budget depth control]]):**
  the full table above stays the goal if time allows; first these 10, seed 0, on `paired-data-v1`:
  Experiment 2's 6 cells; DINOv2 + Depth Anything frozen with `act` and `act-3d`; ViT-Small with
  `act-3d`; and the matched-budget depth control (`policy.input=pointcloud`, `act`).
- **Measured training speed (2026-11-21, `x4090`, `paired-timing`, 3 epochs, `act-3d`, bf16, batch 256):**
  ViT-Tiny fine-tuned 5.15 s per epoch of 20,480 samples (about 4,000 samples/s; run
  `20261121-232801-time_rgb_vitt_ft`), ViT-Tiny frozen 2.4 s (8,500/s; `20261121-233044-time_rgb_vitt_frozen2`),
  ViT-Small fine-tuned 11.5 s (1,800/s; `20261121-232924-time_rgb_vits_ft`). All 26 policies at 20 epochs
  take about 0.127 s per paired sample: 500 k samples, 17.6 h; 1 M, 35 h.

### 10. Evaluate and analyze

- **Purpose:** fill the paper's tables and figures.
- **Main evaluation:** every policy, the depth policy and the expert, with the paper's protocol on the
  4 held-out shapes and on the training shapes.
- **Camera shifts** (Experiment 4): the Experiment 2 policies (seed 0) and the depth policy, with the
  camera moved by 1, 2 and 4 cm and turned by 2, 5 and 10 degrees, at evaluation only.
- **Representation analysis** (Paper Plan §3.3), on held-out shapes:
  - cosine agreement between each RGB policy's fused vector and the depth policy's 3D summary;
  - linear probes from the fused vector to the object's position, orientation and position relative
    to the fingertips.
- **Report:** tables and figures generated from the runs' `metrics.json`.

## Earlier work

- [[experiments/Expert]]:
  - `expert-smoke`, the 50-epoch smoke expert;
  - `expert-v1`: training, cost, profile and reset patch, evaluation and the per-step diagnostic.
- [[experiments/Encoder pilot (DINOv2 and CLIP)]]: the pipeline pilot on `pretrain-images-pilot`.
