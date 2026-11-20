# Current State

Updated: 2026-11-20 19:00 UTC

## Current Objective

Produce the paper in [[project/Paper Plan]] (approved 2026-11-19) by 2026-11-29, under $50 of rented
GPUs. Two headline questions:

1. Can an RGB-and-touch policy match the depth-and-touch policy?
2. What does each kind of distillation contribute: pretraining the image encoder on vision models
   (DINOv2; DINOv2 + Depth Anything), and copying the depth policy's actions, or actions plus its
   3D summary?

Steps and status: [[experiments/Experiment Plan]]. Names: Paper Plan Appendix A.

## Active Work

- **Step 2, `expert-v2`, training on `b4090`.**
  - Run `20261120-082510-train_expert-v2_s0`, queue `expert-v2` (`--ckpt-auto 600 --stop-instance`):
    `scripts/teacher_axis.sh` with `task.env.hideObjectRot=True`
    ([[decisions/0012 Expert does not see the object's orientation]]).
  - At 17:10 UTC: epoch 6,777 of 20,100, about 28,000 env-steps/s, no errors. Full length ends about
    09:30 UTC on 2026-11-21, then the instance stops itself.
  - Training reward has plateaued at roughly 900–1,000 since epoch ~3,700 (6,300: 984; `expert-v1`
    ended at 205). Periodic checkpoints `last_x-axis_ep_<E>_rew_<R>.pth` every 100 epochs are in GCS.
  - **Checkpoints evaluated** (paper protocol, [[experiments/Expert]] "`expert-v2` checkpoint evaluation"):
    CRR 987.5 at epoch 5,000, 1,031.5 at 7,000, 1,031.3 at 7,500 (paper 985.9); TTF 42.9 s (paper
    45.1); 9.5 turns per episode. Flat from 7,000 to 7,500. **Waiting on the user's decision to stop
    early or let it finish.**
- **Point-cloud mode is too slow to record with** (the blocker for steps 4, 5, 8). A vectorized
  version is written and CPU-tested, not yet run on a GPU (see below):
  - 175 env-steps/s at 256 envs on a 3090 (159 with the RGB camera), so 5.12 M demonstrations would
    take about 8 h.
  - Cause: upstream's `fetch_imagined_pointcloud` (`isaacgymenvs/tasks/base/vec_task.py`) loops over
    envs in Python. Per env it deep-copies 21 Open3D link meshes, transforms them and samples 8 points
    each, then draws touch points with `random`.
  - **Fix, written:** `isaacgymenvs/utils/imagined_pc.py` (pure torch), switched on in
    `fetch_imagined_pointcloud` by `task.env.vectorImaginedPc=True` (default off). Tests:
    `tests/test_imagined_pc.py` (transforms, area weighting, touch layout; an Open3D comparison on the
    real STL meshes skips where Open3D won't load, which includes this Mac). Not yet in `task/axis_x_pc`.
    - Sample each link's mesh in its own frame (area-weighted triangles, barycentric points), then apply
      the link pose. A rigid transform keeps the uniform-by-area distribution, so this matches upstream
      in distribution, not bit for bit.
    - Keep upstream's quirks exactly:
      - tip links use `R1·R0·(0.001·p − (0,0,0.02)) + link_pos`, with R0 a 90° turn about z;
      - touch points: 8 per triggered sensor, uniform in a 0.003011 × 0.01 × 0.02 box, rotated and
        translated by the sensor link, in body-index order, padded to 128 with the first point;
      - with no contact, zeros, which `fetch_camera_observations` then replaces.
    - `process_robot_pc` also has a short per-env index loop; measure before touching it.
    - Then rerun `dml.stages.camera_cost task=axis_x_pc`.

## Implementation Status

- **Tests:** CPU suites green (`tests/` under Python 3.8 and 3.11; `infra/tests`).
- **Run on a GPU and checked:**
  - policy camera at the depth camera's pose, created in upstream's camera loop (`task.env.policyRgb`);
  - fixed colors (needed the upstream `color: False` fix);
  - `dml.stages.camera_cost` in both modes ([[decisions/0010 RGB camera at the depth camera's pose]]).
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
  `camera_cost:`, `colors:` in `config.yaml`. `expert_v2.yaml` still points at the training run's
  `x-axis.pth`; `depth_policy_v1` points at a model that doesn't exist yet. The old `exp/R1|D2p|V5.yaml`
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

- **`b4090`** (61551222; RTX 4090, Ryzen 9 9950X3D, $0.451/hr): training `expert-v2`; stops itself.
- **`work`** (61611896; RTX 3090, i7-12700KF, power-capped at 250 W, $0.311/hr): **stopped** at 17:07
  UTC; its disk is kept (holds `expert-v1`'s `x-axis.pth`). Restart with `gpu start work` or rent anew.
- **Personal-account instances** `eval`, `r1b`, `trace` show as `gone?` (the CLI key acts on the Vast
  team). The owner should check the personal account in the console.
- **Spent (Vast team):** $11.41 of the $50; $38.59 credit left (checked 17:15 UTC). About $2.40 of it
  was `work` sitting idle after a queue started without `--stop-instance`.

## Open Questions

In blocking order ([[project/Open Questions]]):

1. Recording speed in point-cloud mode, and therefore the sizes of `expert-demos` and `paired-data`.
2. When to stop `expert-v2` (checkpoint evaluations).
3. Whether upstream BC gives a good enough depth policy.
4. The 3D-summary loss weight.

## Next Actions

1. **User decides whether to stop `expert-v2` early** (evaluated above; done, and $0.10). To evaluate
   later epochs: `infra/smoke/eval_teacher_ckpt.sh 20261120-082510-train_expert-v2_s0 <EPOCH>
   'evaluate.overrides=["task.env.hideObjectRot=True"]'` in a `queue --stop-instance` job file. Not
   every hundredth epoch has a periodic checkpoint (6,000 is missing).
2. **Check the vectorized point cloud on a GPU:** run `tests/test_imagined_pc.py` with the image's
   Open3D; then compare upstream and `vectorImaginedPc=True` on the live task (per-link point means and
   spreads, touch-point boxes, the 808-point observation); then rerun
   `dml.stages.camera_cost task=axis_x_pc` with the flag. If it holds, add the flag to `task/axis_x_pc`.
3. **When `expert-v2` is final:** promote it to `pretrained/expert-v2`, then run step 4 (`expert-demos`
   on the training shapes with the wrapper) and step 5 (depth policy BC) on the same machine. Dry-run
   `collect kind=paired`, `evaluate driver.kind=depth|rgb` and the wrappers on a small env count first.
