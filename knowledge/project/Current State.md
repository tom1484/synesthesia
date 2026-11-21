# Current State

Updated: 2026-11-21 07:05 UTC

## Current Objective

Produce the paper in [[project/Paper Plan]] (approved 2026-11-19) by 2026-11-29, under $50 of rented
GPUs. Two headline questions:

1. Can an RGB-and-touch policy match the depth-and-touch policy?
2. What does each kind of distillation contribute: pretraining the image encoder on vision models
   (DINOv2; DINOv2 + Depth Anything), and copying the depth policy's actions, or actions plus its
   3D summary?

Steps and status: [[experiments/Experiment Plan]]. Names: Paper Plan Appendix A.

## Active Work

- **Step 4 done: `expert-demos-v1`**, 5,120,000 transitions in 100 compact files (32.7 GB) on `rec` and in
  GCS (`datasets/expert-demos-v1`, with `MANIFEST.json`); every file decoded and checked
  ([[experiments/Experiment Plan]], step 4).
- **Step 5 running on `w4090`: run `20261121-065727-train_depth-policy-v1_s0`** (queue `bc-v1`,
  `--stop-instance`), `train_depth_policy.sh {CKPT_DIR} expert-demos-v1 5000`, started 06:57 UTC. The user
  approved a 5,000-iteration cap with evaluations along the way and an early stop on plateau.
  - 7.7 s per iteration (load 3.1 s, train 4.2 s), so 5,000 ends about 17:40 UTC, about $5. Checkpoints
    `model_bc_<it>.pth` every 50 iterations in the run's checkpoint directory (and in GCS).
  - Queue `evalwatch-v1` runs `dml/wrappers/eval_depth_ckpts.sh train_depth-policy-v1_s0 500 1000 2000
    3000 4000 5000`: as each checkpoint appears it starts its own self-stopping queue
    `eval-<run>-it<N>` (run names `eval_depth_train_depth-policy-v1_s0_it<N>`; 500 episodes, all 16
    shapes, per-shape results in `metrics.json`). Expected near 08:05, 09:05, 11:15, 13:25, 15:30, 17:40 UTC.
  - Loading is now 40% of an iteration (the Ryzen 5 5500 is slower than `rec`'s 7700X); prefetching the
    next iteration's files in a thread would bring it near 4.3 s, for later BC runs.
- **Dry runs on a GPU, all exit 0** (with the 2-iteration smoke checkpoint
  `20261121-013132-bc_smoke_compact_vec/model_bc_2.pth`):
  - `evaluate driver=depth_policy_v1 task=axis_x_pc` (`20261121-032548-eval_depth_dryrun`, 16 episodes,
    CRR −90.8 as expected of an untrained policy);
  - `collect collect.kind=paired` (`20261121-032725-collect_paired_dryrun`, 160 images with point clouds
    in `/workspace/datasets/paired-dryrun` on `rec`; contents not inspected yet).
- Infra race seen: two `--stop-instance` queues finishing within seconds; the first stopped the instance
  before the second recorded its exit and last upload (pushed by hand afterwards). Known limitation in
  infra/GUIDE.md; for parallel workers, use one queue per worker but `--stop-instance` on only the last.
- **Step 2 done: `expert-v2` = epoch 12,000** of run `20261120-082510-train_expert-v2_s0`, stopped early by
  the user at epoch 12,081 (00:03 UTC 2026-11-21). Promoted to `pretrained/expert-v2/model.pth` (in GCS,
  with `PROVENANCE.json`); `driver=expert_v2` reads it.
  - Paper protocol: CRR 1112.4 ± 365.4, TTF 44.8 s, 10.2 turns (held-out shapes 9.2, training 10.5),
    against the paper's 985.9 and 45.1 s. Reproduced through the config: 1106.2
    ([[experiments/Expert]], "`expert-v2` checkpoint evaluation").
- **Point-cloud recording is no longer the blocker.** `task.env.vectorImaginedPc` (on in `task/axis_x_pc`
  and `dml/wrappers/collect_expert_demos.sh`) replaces upstream's per-env Open3D loop
  ([[decisions/0015 Vectorized point cloud reproduces Open3D's fixed triangles]]).
  - Checked on the live task against upstream (`dml.sim.check_imagined_pc`, run
    `20261121-002351-check_imagined_pc_v3`): same distribution of robot points per point, same touch
    points; 0.84 ms per call against 260 ms.
  - On `b4090`: 1,347 env-steps/s without the RGB camera (upstream loop: 198), 942 with it at 1,024
    envs. The paper's 5.12 M demonstrations take about 1.1 h ([[experiments/Experiment Plan]], step 3).
  - Trap found: Open3D's `sample_points_uniformly` gives each of a link's 8 points a fixed triangle; an
    area-uniform version failed the live check.
  - `process_robot_pc`'s short per-env loop was not touched; rendering now limits the camera runs.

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
- **`w4090`** (61765642; RTX 4090 at 350 W, PCIe Gen3 ×16, Ryzen 5 5500, 31 GB RAM, 200 GB disk, Texas,
  $0.469/hr): running step 5; stops itself when BC and every evaluation queue are done. Holds
  `expert-demos-v1` (pulled from GCS in 12.7 min) and `pretrained/expert-v2`.
- **`b4090`** (61551222): **destroyed** 2026-11-21 at the user's request; everything from it is in GCS.
- **`work`** (61611896; RTX 3090, i7-12700KF): **stopped**; disk kept.
- **Personal-account instances** `eval`, `r1b`, `trace` show as `gone?` (the CLI key acts on the Vast
  team). The owner should check the personal account in the console.
- **Spent (Vast team):** $16.24 of the $50; $33.76 credit left (`vastai show user`, 03:35 UTC
  2026-11-21).

## Open Questions

In blocking order ([[project/Open Questions]]):

1. Whether upstream BC gives a good enough depth policy.
2. Sizes of `expert-demos` and `paired-data`: speed is solved; disk (about 20 KB per transition) is now
   the limit.
3. The 3D-summary loss weight.

## Next Actions

1. **Read each BC checkpoint evaluation** as it lands (GCS `experiments/*eval_depth_train_depth-policy-v1_s0_it*`):
   CRR, TTF, turns on training and held-out shapes, against `expert-v2` (CRR 1112). Report to the user;
   stop BC early (end the `bc-v1` queue session first, as in infra/GUIDE.md) once evaluations plateau.
2. Promote the chosen checkpoint to `pretrained/depth-policy-v1/model.pth` (with `PROVENANCE.json`).
3. Regenerate and inspect a paired-data dry run (images, clouds, 3D summary, actions) before step 8.
4. Report stage (`dml/report`): tables and figures from `metrics.json`; CPU only.
