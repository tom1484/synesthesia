# Current State

Updated: 2026-11-23 02:00 UTC

## Current Objective

Produce the paper in [[project/Paper Plan]] (approved 2026-11-19) by 2026-11-29, under $50 of rented
GPUs. Two headline questions:

1. Can an RGB-and-touch policy match the depth-and-touch policy?
2. What does each kind of distillation contribute: pretraining the image encoder on vision models
   (DINOv2; DINOv2 + Depth Anything), and copying the depth policy's actions, or actions plus its
   3D summary?

Steps and status: [[experiments/Experiment Plan]]. Names: Paper Plan Appendix A.

## Active Work

Steps 1–9 are done (step 9 for the 10-policy starting table): `expert-v2`, `expert-demos-v1`, `depth-policy-v1` (CRR 853, 77% of the expert),
`paired-data-v1` (640 k) and `paired-data-heldout-v1` (20 k), all in GCS. Step 9 starts from a 10-policy
table ([[decisions/0017 Starting policy table, recording noise and a matched-budget depth control]]).

Steps 6 and 7 done: `pretrain-images-v1` (100,096 images; caches `.dinov2-l14`, `.depth-anything-v2-l`);
`enc-dino`, `enc-dino-da`, `enc-dino-da-vits` (30 epochs; best val loss 0.132, 0.080, 0.064) promoted to
`pretrained/` and in GCS.

All 10 starting policies trained (20 epochs, seed 0) and evaluated (500 episodes, all 16 shapes, mean
actions, `task=axis_x_pc`; CRR standard error about 23; training shapes 377 episodes, held-out 123):

| # | Policy | Val BC | CRR | Training shapes | Held-out | Turns |
| --- | --- | --- | --- | --- | --- | --- |
| | depth policy (`depth-policy-v1`) | | 852.8 | | | 7.83 |
| 1 | RGB, no encoder, `act` | 0.0472 | 819.2 | 850.5 | 723.3 | 7.54 |
| 2 | RGB, no encoder, `act-3d` | 0.0528 | 812.4 | 863.3 | 656.6 | 7.48 |
| 3 | RGB, `enc-dino`, `act` | 0.0487 | 802.1 | 828.6 | 721.0 | 7.37 |
| 4 | RGB, `enc-dino`, `act-3d` | 0.0534 | 770.5 | 810.8 | 647.2 | 7.09 |
| 5 | RGB, `enc-dino-da`, `act` | 0.0491 | 804.0 | 819.8 | 755.8 | 7.38 |
| 6 | RGB, `enc-dino-da`, `act-3d` | 0.0538 | 812.0 | 841.5 | 721.3 | 7.48 |
| 7 | RGB, `enc-dino-da` frozen, `act` | 0.0505 | 798.8 | 812.2 | 757.6 | 7.36 |
| 8 | RGB, `enc-dino-da` frozen, `act-3d` | 0.0574 | 793.1 | 825.2 | 694.8 | 7.32 |
| 9 | RGB, `enc-dino-da-vits`, `act-3d` | 0.0574 | 797.6 | 818.8 | 732.5 | 7.32 |
| 10 | point-cloud control, `act` | 0.0955 | 733.2 | 776.0 | 602.0 | 6.74 |

Runs: `queues/policies-a`, `policies-b2`, `policies-c` on `x4090` (`*-train_rgb_<cell>_s0`,
`*-eval_rgb_<cell>_s0`), all in GCS. Overfitting check (rerun of #4 with
`policy.heldout_dataset=paired-data-heldout-v1`, `save_epochs=[5,10,15]`; `*-train_rgb_dino_act-3d-ho_s0`):
held-out-shape BC falls every epoch (0.287 -> 0.0601; val 0.0530), so BC does not overfit. Closed-loop CRR
by checkpoint (overall / training shapes / held-out shapes): ep5 814.6 / 841.3 / 732.8; ep10 843.6 / 885.2 /
716.0; ep15 786.8 / 820.2 / 684.5; ep20 784.6 / 818.5 / 680.8 (SE ~22 overall, ~45 held-out). Epoch 20
reproduces #4 (770.5 / 647.2) within noise; the ep10 -> ep20 drop (59, ~1.9 SE) is suggestive, not
established. Lower BC past epoch 10 does not buy CRR.

`act-3d` weight: 0.3 ([[decisions/0018 act-3d summary weight 0.3]]; the sweep's four weights are within
noise of each other). The control's pipeline is verified: the depth policy's own weights in
`PointCloudPolicy` reproduce its 3D summary exactly and reach val BC 0.0056 (with upstream's ±5 clamp on
the normalized observation; 0.50 without it, which only matters for the depth policy's own statistics).

On `x4090` (from 01:50 UTC 2026-11-23): queues `cam-a`, `cam-b` ran Experiment 4's camera shifts (#1–#6
and the depth policy; shift 1, 2, 4 cm; turn 2, 5, 10 degrees; 42 evals named `eval_cam_<policy>_<shift>`).
13 of them hit CUDA OOM when the overfit evals ran as a third simulator (keep at most 2 simulators plus 1
training, or 1 simulator plus 2 trainings); they rerun in queue `cam-redo` (06:06 UTC). Queue `seeds` trains and
evaluates seeds 1 and 2 of #1–#6 (`*-train_rgb_<cell>_s<seed>`, ~14 h); queue `overfit` then trains
`train_rgb_dino_act-ho_s0`. tmux `final-stop` (`/workspace/final_stop2.sh`) waits for `overfit`, `seeds`, `cam-redo`, then
stops the instance. Run and queue names may not contain '.' (`0d6915f`).

Seeds 0–2 of #1–#6 (queue `seeds` done 21:19 UTC 2026-11-23; evaluation seed 0, 500 episodes each;
mean ± standard error over the 3 seeds; training / held-out shapes are 3-seed means):

| # | Policy | Seed 0 / 1 / 2 | Mean | Training shapes | Held-out shapes |
| --- | --- | --- | --- | --- | --- |
| 1 | no encoder, `act` | 819 / 792 / 850 | 820.3 ± 16.7 | 853.7 | 717.7 |
| 2 | no encoder, `act-3d` | 812 / 804 / 788 | 801.6 ± 7.2 | 835.2 | 698.6 |
| 3 | `enc-dino`, `act` | 802 / 818 / 786 | 802.1 ± 9.3 | 828.0 | 722.7 |
| 4 | `enc-dino`, `act-3d` | 771 / 790 / 834 | 798.2 ± 18.9 | 837.5 | 677.6 |
| 5 | `enc-dino-da`, `act` | 804 / 828 / 810 | 813.9 ± 7.1 | 843.9 | 722.2 |
| 6 | `enc-dino-da`, `act-3d` | 812 / 810 / 815 | 812.2 ± 1.6 | 836.0 | 739.4 |

All six lie within 22 of each other, inside about 1.5 standard errors: with the depth policy as the
target, neither pretrained encoders nor `act-3d` change CRR. One cell's seeds spread up to 63 (#4), so
single-seed gaps of that size are noise. Copying the depth policy is easy at this budget (the depth policy
copying the expert reaches only ~410–425 at the same 12 M samples;
[[plans/Noise and Expert-Label Experiments]]), which motivates the expert-label runs.

Experiment 4 (camera shifts) results, CRR (change from unshifted), 500 episodes each, SE ~20:

| Policy | Unshifted | 1 cm | 2 cm | 4 cm | 2° | 5° | 10° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| depth policy | 852.8 | 697 (−156) | 420 (−433) | 174 (−679) | 737 (−115) | 363 (−490) | 123 (−730) |
| #1 none, `act` | 819.2 | 596 (−223) | 237 (−582) | 106 (−714) | 442 (−377) | 133 (−686) | 55 (−764) |
| #2 none, `act-3d` | 812.4 | 543 (−270) | 215 (−597) | 60 (−753) | 413 (−400) | 92 (−720) | 38 (−774) |
| #3 `enc-dino`, `act` | 802.1 | 533 (−269) | 222 (−580) | 72 (−731) | 382 (−420) | 122 (−680) | 44 (−758) |
| #4 `enc-dino`, `act-3d` | 770.5 | 499 (−272) | 239 (−531) | 83 (−688) | 373 (−397) | 132 (−638) | 77 (−694) |
| #5 `enc-dino-da`, `act` | 804.0 | 565 (−239) | 319 (−485) | 124 (−680) | 467 (−337) | 159 (−645) | 115 (−689) |
| #6 `enc-dino-da`, `act-3d` | 812.0 | 548 (−264) | 237 (−575) | 107 (−705) | 446 (−366) | 170 (−642) | 69 (−743) |

Every policy, the depth teacher included, collapses by 4 cm or 5°. The RGB students lose more than the
teacher at small shifts (1 cm, 2°). Neither pretrained encoders nor `act-3d` buy robustness; `enc-dino-da` +
`act` is mildly best among the students at 2 cm and 2°. Single seed; #7–#9 and the control were not run.
(`/workspace/camtable.py` builds this table.)

Every dataset and pretrained model is in GCS (`/workspace/push_all.sh`, 09:14 UTC). `x4090` was stopped overnight and restarted with its GPU.

Then: encoder probes; evaluations (step 10).

## Implementation Status

- **Tests:** CPU suites green (`tests/` under Python 3.8 and 3.11; `infra/tests`).
  `tests/test_imagined_pc.py`'s Open3D comparisons skip on this Mac (Open3D won't load next to torch) and
  pass on instances (`pip install pytest` first; the image has none).
- **Run on a GPU and checked:**
  - policy camera at the depth camera's pose, created in upstream's camera loop (`task.env.policyRgb`);
  - fixed colors (needed the upstream `color: False` fix);
  - `dml.stages.camera_cost` in both modes ([[decisions/0010 RGB camera at the depth camera's pose]]);
  - `vectorImaginedPc` (`dml.sim.check_imagined_pc`) and `evaluate` with `driver=expert_v2`.
- **Written and tested on CPU only, never run on a GPU:**
  - `collect` kinds `images` (half the envs at the policy pose, `cameras=pretrain_mixed`) and `paired`
    (`dml.sim.record.record_paired`, `dml.sim.depth_policy.DepthPolicy`);
  - `evaluate` driver kinds `depth` and `rgb`, and camera shifts;
  - `objectSubset`/`objectAssign` task patch (and `collect.objects=train|heldout`);
  - `dml/wrappers/collect_expert_demos.sh` (256 envs, one iteration of 200 × FILES steps, because
    upstream names files by step index) and `dml/wrappers/train_depth_policy.sh`;
  - Depth Anything V2 teacher ([[decisions/0014 Depth Anything features pooled to the patch grid]]);
  - `train_policy` and `RGBPolicy` ([[decisions/0013 RGB policy layers and the 3D-summary loss]]);
  - `probe` (kinds `policy`, `depth`, `encoder`).
- **Configs:** `driver/expert_v1|expert_v2|rgb|depth_policy_v1`, `depth/depth_policy_v1`,
  `task/axis_x_pc`, `cameras/policy|pretrain_mixed`, `teachers/dinov2|dinov2_da`; `policy:`, `probe:`,
  `camera_cost:`, `colors:` in `config.yaml`. `expert_v2.yaml` reads `pretrained/expert-v2`;
  `depth_policy_v1` points at a model that doesn't exist yet. The old `exp/R1|D2p|V5.yaml`
  are not renamed.
- **Not written:** the report (tables and figures from `metrics.json`); experiment configs under the
  new names (`exp/`).
- **Upstream patches** (`# dml:`) are listed in [[architecture/modules/Upstream Task and Distillation]]:
  - contact slots padded to 49; the reset patch; `initRotX`/`initRotXRandom`; `hideObjectRot`;
  - `objectSubset`/`objectAssign`; `policyRgb` camera; honoring `color: False`.
- **Infra:** working ([[architecture/modules/Infra Contract]], `infra/GUIDE.md`).
  - Always use `queue --stop-instance` for unattended runs.
  - `gpu launch` is now safe to run concurrently.
  - Data traps:
    - GCS downloads to Vast cost about $0.12/GB, so record and train on the same machine;
    - upstream `.pt` demonstrations are about 20 KB per transition (float32 808-point cloud).

## Instances and budget

- **`rec`** (61729770): **destroyed** 2026-11-21 ~04:10 UTC. Its GPU was rented by someone else while it
  was stopped (`gpu start` hung; Vast: "Required resources are currently unavailable, state change
  queued"; the queued start was cancelled with `vastai stop instance`). Everything needed was in GCS.
  **Lesson:** stopping between steps can lose the machine; push a dataset to GCS before any stop.
- **`w4090`** (61765642): **stopped, GPU taken.** `gpu start` at 22:45 UTC 2026-11-21 got "Required
  resources are currently unavailable, state change queued", like `rec`; the queued start was cancelled
  (`vastai stop instance`). Its disk (billed) holds `expert-demos-v1`, `pretrained/expert-v2` and the BC
  run, all also in GCS. Destroy once the user agrees.
- **Lesson (twice now):** a stopped Vast instance often cannot be restarted. Keep a machine running
  from one step straight into the next, push anything needed to GCS, and use `--stop-instance` only
  where the next step will run elsewhere anyway.
- **`t4090`** (offer 58010958; RTX 4090, Ryzen 9 7950X3D, 31 GB RAM, 300 GB disk, Türkiye, $0.483/hr):
  being launched for the step-9 cost measurement, then steps 8, 6 and 7.
- **`b4090`** (61551222): **destroyed** 2026-11-21 at the user's request; everything from it is in GCS.
- **`work`** (61611896; RTX 3090, i7-12700KF): **stopped**; disk kept.
- **Personal-account instances** `eval`, `r1b`, `trace` show as `gone?` (the CLI key acts on the Vast
  team). The owner should check the personal account in the console.
- **Spent (Vast team):** $21.92 of the $50; $28.08 credit left (`vastai show user`, 17:50 UTC
  2026-11-21). The 32.7 GB GCS download to `w4090` is billed by Google, not Vast (about $4).

## Open Questions

In blocking order ([[project/Open Questions]]):

1. Whether upstream BC gives a good enough depth policy.
2. Sizes of `expert-demos` and `paired-data`: speed is solved; disk (about 20 KB per transition) is now
   the limit.
3. The 3D-summary loss weight.

## Next Actions

1. Watch `step6` and `policies-a`; read #1 and #10's validation losses; evaluate both (`driver=rgb` /
   `driver=pc`, `task=axis_x_pc`, 500 episodes). `driver.kind=pc` has not run on a GPU yet.
2. Step 7 on `x4090` once features exist; check the train_encoder settings against the pilot first.
3. The `act-3d` weight sweep (`enc-dino`, a few weights, short runs), then policies #2–#9.
4. Keep `x4090` running between steps (two lost GPUs); push every new dataset or model to GCS.
