# Current State

Updated: 2026-11-21 01:40 UTC

## Current Objective

Produce the paper in [[project/Paper Plan]] (approved 2026-11-19) by 2026-11-29, under $50 of rented
GPUs. Two headline questions:

1. Can an RGB-and-touch policy match the depth-and-touch policy?
2. What does each kind of distillation contribute: pretraining the image encoder on vision models
   (DINOv2; DINOv2 + Depth Anything), and copying the depth policy's actions, or actions plus its
   3D summary?

Steps and status: [[experiments/Experiment Plan]]. Names: Paper Plan Appendix A.

## Active Work

- **Step 4, `expert-demos-v1`, recording on `rec`** (5.12 M transitions = 100 files, the paper's size):
  two workers (`queue demos-v1-w0|w1`, 50 files each, `--stop-instance`) of
  `dml/wrappers/collect_expert_demos.sh /workspace/pretrained/expert-v2/model.pth expert-demos-v1 <w> 50
  task.env.hideObjectRot=True`, started 01:28 UTC. A file per worker every 159 s, so done about 03:40
  UTC; then `rec` stops itself. Files go to `/workspace/datasets/expert-demos-v1/` on `rec` (not GCS).
  - Compact format, 6.4 KB per transition, 32.7 GB in all
    ([[decisions/0016 Compact demonstration files]]); written by the version before the
    per-coordinate padding fix (negligible; see the decision).
  - Dry runs on `rec`: `20261121-012324-collect_expert-demos-dryrun-compact` (one file) and BC smoke tests
    `20261121-012505-bc_smoke_compact`, `20261121-013132-bc_smoke_compact_vec` (2 iterations each, same
    losses 8.4203 → 4.1537).
- **BC speed is the next problem (step 5):** about 42 s per iteration (4 files, 128 minibatches) before
  batching the padded-point loop, 28 s after, measured while recording shared the GPU. The wrapper's
  example of 2,000 iterations would take 15–23 h. Measure on an idle GPU; the rest is probably loading
  (`extend` of 204,800 single tensors, then `stack`).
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

- **`rec`** (61729770; RTX 3090 at 260 W on a PCIe Gen4 ×1 link, Ryzen 7 7700X, 61 GB RAM, 200 GB disk,
  Florida, $0.269/hr): recording `expert-demos-v1`, stops itself. Holds `pretrained/expert-v2` and the
  dataset. 774 env-steps/s in point-cloud mode (b4090: 1,347). If `gpu start rec` fails later because
  the GPU was taken, the dataset is stuck on its disk: see infra/GUIDE.md, Troubleshooting.
- **`b4090`** (61551222; RTX 4090, Ryzen 9 9950X3D): **stopped** 01:30 UTC; disk kept (60 GB, nothing
  needed on it: the training run and `expert-v2` are in GCS). Destroy when no longer wanted.
- **`work`** (61611896; RTX 3090, i7-12700KF): **stopped**; disk kept.
- **Personal-account instances** `eval`, `r1b`, `trace` show as `gone?` (the CLI key acts on the Vast
  team). The owner should check the personal account in the console.
- **Spent (Vast team):** $15.52 of the $50; $34.48 credit left (`vastai show user`, 01:33 UTC
  2026-11-21). `expert-v2` training cost about $7; the recording about $0.60 more.

## Open Questions

In blocking order ([[project/Open Questions]]):

1. Whether upstream BC gives a good enough depth policy.
2. Sizes of `expert-demos` and `paired-data`: speed is solved; disk (about 20 KB per transition) is now
   the limit.
3. The 3D-summary loss weight.

## Next Actions

1. **When `expert-demos-v1` is done** (about 03:40 UTC; `rec` stops itself): `gpu start rec`, check 100
   files `teacher_batch_{0,1}_{0..49}.pt` of 326,915,301 bytes each, both queues' exit codes, and the
   collection logs' reward lines. Write `MANIFEST.json` (run IDs, commit, counts, format).
2. **Measure BC on an idle GPU**, find what the 28 s per iteration is, fix it if cheap, then choose the
   iteration count for step 5 (how many passes over 5.12 M upstream intended) and start
   `dml/wrappers/train_depth_policy.sh` on `rec` with `--stop-instance`.
3. Evaluate the depth policy (`evaluate driver.kind=depth`), first dry-run on a small env count.
