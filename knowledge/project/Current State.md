# Current State

Updated: 2026-11-22 19:40 UTC

## Current Objective

Produce the paper in [[project/Paper Plan]] (approved 2026-11-19) by 2026-11-29, under $50 of rented
GPUs. Two headline questions:

1. Can an RGB-and-touch policy match the depth-and-touch policy?
2. What does each kind of distillation contribute: pretraining the image encoder on vision models
   (DINOv2; DINOv2 + Depth Anything), and copying the depth policy's actions, or actions plus its
   3D summary?

Steps and status: [[experiments/Experiment Plan]]. Names: Paper Plan Appendix A.

## Active Work

Steps 1–5 and 8 are done: `expert-v2`, `expert-demos-v1`, `depth-policy-v1` (CRR 853, 77% of the expert),
`paired-data-v1` (640 k) and `paired-data-heldout-v1` (20 k), all in GCS. Step 9 starts from a 10-policy
table ([[decisions/0017 Starting policy table, recording noise and a matched-budget depth control]]).

Steps 6 and 7 done: `pretrain-images-v1` (100,096 images; caches `.dinov2-l14`, `.depth-anything-v2-l`);
`enc-dino`, `enc-dino-da`, `enc-dino-da-vits` (30 epochs; best val loss 0.132, 0.080, 0.064) promoted to
`pretrained/` and in GCS. Policies #1 and #10 trained and evaluated (500 episodes, all 16 shapes, mean
actions, `task=axis_x_pc`):

| Policy | Val BC | CRR (std) | Turns | Ended: tilt / fall / timeout |
| --- | --- | --- | --- | --- |
| depth policy (`depth-policy-v1`) | | 853 | | |
| #1 RGB, no pretraining, `act` (`20261122-080420-eval_rgb_none_act_s0`) | 0.0472 | 819 (504) | 7.54 | 0.38 / 0.05 / 0.57 |
| #10 point-cloud control, `act` (`20261122-080909-eval_pc-control_act_s0`) | 0.0955 | 733 (509) | 6.74 | 0.45 / 0.07 / 0.48 |
| #3 RGB, `enc-dino`, `act` (`20261122-181310-eval_rgb_dino_act_s0`) | 0.0487 | 802 | 7.37 | 0.40 / 0.06 / 0.55 |

`act-3d` weight: 0.3 ([[decisions/0018 act-3d summary weight 0.3]]; the sweep's four weights are within
noise of each other). The control's pipeline is verified: the depth policy's own weights in
`PointCloudPolicy` reproduce its 3D summary exactly and reach val BC 0.0056 (with upstream's ±5 clamp on
the normalized observation; 0.50 without it, which only matters for the depth policy's own statistics).

On `x4090` (restarted 16:37 UTC 2026-11-22), queues `policies-b2` (#5 `rgb_dino-da_act_s0`, #7
`rgb_dino-da-frozen_act_s0`, each then evaluated) and `policies-c` (#2, #4, #6, #8, #9 with `act-3d`,
weight 0.3, each then evaluated; #9 needs `policy.arch=vit_small`). Run and queue names may not contain
'.' (`0d6915f`).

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
