# Current State

Updated: 2026-11-20

## Current Objective

Produce the paper in [[project/Paper Plan]] (approved by the user on 2026-11-19) within 10 days and under
$50 of rented GPUs, by 2026-11-29. Two headline questions:

1. Can an RGB-and-touch policy match the depth-and-touch policy?
2. What does each kind of distillation contribute? Two sources are compared:
   - pretraining the image encoder on vision models (DINOv2; DINOv2 + Depth Anything);
   - copying the depth policy's actions, or its actions plus its 3D summary.

How each step runs, and its status: [[experiments/Experiment Plan]]. Names follow the paper plan's
Appendix A; old letter labels map to them in [[decisions/0009 Plan follows the paper plan]].

## Active Work

- **Step 2, `expert-v2`: the full run is training** (approved 2026-11-20). Run
  `20261120-082510-train_expert-v2_s0` on `b4090`, queue `expert-v2` with `--ckpt-auto 600
  --stop-instance`, started 08:25Z at about 29,000 env-steps/s: about 25 h for 20,100 epochs.
  - Settings: `scripts/teacher_axis.sh` with `task.env.hideObjectRot=True`, 8,192 envs, on a 4090
    with a fast desktop CPU (`b4090`: Ryzen 9 9950X3D, 28,100 env-steps/s, about 26 h for 20,100
    epochs, about $12).
  - Evaluate checkpoints while it trains and stop early once turns per episode stop improving.
  - The training scripts and configs for the later steps are written while it trains. Nothing that
    needs `expert-v2` starts before it finishes.

## Done so far

- **Implementation while `expert-v2` trains** (2026-11-20, commits 79f377c..3075498, 76 CPU tests pass):
  - policy camera at the depth pose (224, fov 69.4), created inside upstream's camera loop
    (`task.env.policyRgb`; cameras added later read other envs' images); fixed colors work after
    fixing upstream's `color: False` repaint bug; camera shifts for RGB and depth evaluation;
  - `objectSubset` patch; `camera_cost`, `probe`, `train_policy` stages; RGB policy and losses;
    Depth Anything V2 teacher; paired-data recording; depth-policy loader; expert-demos and BC
    wrappers (`dml/wrappers/`); driver kinds rl_games / depth / rgb in `evaluate`.
  - **Mid-flight:** point-cloud mode runs only 175 env-steps/s at 256 envs (upstream's per-env
    Open3D loop in `vec_task.fetch_imagined_pointcloud`). Next: vectorize it on the GPU (sample each
    link's mesh in its own frame, then apply the link pose; same distribution) before recording
    expert-demos or paired-data.
  - **Camera cost** (`20261120-09*-cost_camera_*`, RTX 3090, i7-12700KF; env-steps/s):
    point-cloud mode 175 at 256 envs without the RGB camera, 159 with it, 134 at 64 envs;
    legacy mode (no point clouds) 1,957 at 256 envs and 5,866 at 1,024 without capture, 930 and
    1,184 capturing every step. RGB about 23 KB per frame with zlib (150 KB raw).
  - `work` sat idle from 09:24 to 17:07 (queue run without `--stop-instance`, about $2.40); stopped.
  - GCS downloads to Vast cost about $0.12/GB: record and train on the same machine.
- **Step 2 fix test** (2026-11-20, [[experiments/Expert]], Fix test): hiding the object's
  quaternion from the expert, as the paper's input list does, removes the two-turn wall: 4.66 turns
  per episode, CRR 512 and 38.5 s survival after 1,300 epochs. Random starts on top did worse.
- **Step 1, compute check** (2026-11-20, [[experiments/Expert]], Compute check):
  - The GPU's physics is the limit; the CPU uses about 1.5 cores.
  - 16,384 or 24,576 environments run only 6–10% faster than 8,192.
  - A 4090 runs 1.25 times `expert-v1`'s 3090.
  - Timing tool: `infra/smoke/teacher_bench.sh`.
- **`expert-v1`** ([[experiments/Expert]]):
  - Trained 33.1 h on a fast-CPU RTX 3090 (run `20261101-171330-R1-full`, about $8.50), after a reset
    patch that made training 1.44× faster with the simulation unchanged.
  - Evaluated with the paper's protocol: reward per episode 208 against the paper's 986, survival
    12.7 s against 45.1 s.
  - Diagnosed: episodes end after about two turns, where the observed quaternion returns to its start
    value. The fix needs a retrain.
- **`expert-smoke`:** the 50-epoch smoke expert (`pretrained/privteacher-axis-x-smoke`).
- **Encoder pilot** ([[experiments/Encoder pilot (DINOv2 and CLIP)]]):
  - DINOv2 + CLIP copied into ViT-Tiny on 25,600 pilot images, 3 seeds.
  - The pipeline works end to end: recording, feature caches, distillation, upload.
  - Lessons: about 95 min per run on an RTX 3060; validation flattens at 18,000 images, so more images
    are the lever; the seed spread is ±0.0005.
- **Evaluation code:** `dml.stages.evaluate` runs the paper's protocol for any rl_games policy.
- **Knowledge cleanup** (2026-11-19):
  - The paper plan replaces the course proposal and the letter IDs.
  - New decisions: [[decisions/0009 Plan follows the paper plan]],
    [[decisions/0010 RGB camera at the depth camera's pose]],
    [[decisions/0011 Success and the main metric]].

## Implementation Status

- **Infra: working and validated** (Vast CLI path); see `infra/GUIDE.md` and `infra/docs/VALIDATION.md`.
  - `queue --stop-instance` runs jobs in a row and stops the instance itself. Use it for every
    unattended run.
  - Collaborator setup is documented in `infra/GUIDE.md` (Collaborators) and not tested with a second
    account. Waiting on the owner: the Vast team and the invites.
- **Upstream patches** (`# dml:`): axis contact slots padded to 49; the reset patch; an optional start
  rotation about x (`initRotX`, or random with `initRotXRandom`); `hideObjectRot`. List: [[architecture/modules/Upstream Task and Distillation]].
- **`dml/`** ([[plans/Experiment Code Layout]]):
  - Built:
    - data formats and splits;
    - the image recorder and `collect`;
    - DINOv2 and CLIP feature extraction (`extract`, in `python-feat`);
    - ViT-Tiny/Small with Theia translators and `train_encoder`;
    - `evaluate`;
    - `tracking` (TensorBoard and W&B).
  - To build:
    - the policy camera with fixed colors;
    - the object-selection patch;
    - Depth Anything features;
    - wrappers for upstream's `collect` and BC trainer;
    - RGB policy training with the 3D-summary loss;
    - probes and the representation analysis;
    - camera shifts at evaluation;
    - the report.
  - Config and run names still use the old labels (`dml/cfg/exp/R1.yaml`, `D2p.yaml`, `V5.yaml`).
    Rename them when the new configs are written.
  - Tests: 64 pass and 4 skip under Python 3.8 (checked 2026-11-04).
- **W&B:** runs go to `cchen3011-georgia-institute-of-technology/dml-final`.
- **Image:** `py38-cu121-8a9790f078a1`, pinned in `infra/docker/IMAGE`.

## Instances and budget

- **The Vast CLI now acts on the team** (checked 2026-11-19: `is_team: true`, $25.00 credit, no
  instances). Creating the team copied the personal key into it.
  - `eval`, `r1b` and `trace` were rented on the personal account, so the team key can't see them
    and `gpu status` shows them as `gone?`. Their runs are in GCS. The owner checks the personal
    account in the console and destroys any that remain, since stopped instances still bill for disk.
  - The owner may replace the copied key with a fresh team key (`infra/GUIDE.md`, Collaborators).
- **`b4090`** (RTX 4090, Ryzen 9 9950X3D, $0.451/hr) restarted by itself on 2026-11-20 (a queued
  `gpu start`, about 2 h idle) and now trains `expert-v2`; it stops itself when the queue ends. `b3090`, `fx1` and `fx2`
  were destroyed after their runs were uploaded.
- **Spent since 2026-11-19:** about $3 of the $50 budget (compute check $0.50, fix test $2.30).

## Open Questions

In the order they block work ([[project/Open Questions]]):

1. The RGB camera's field of view, colors and recording cost.

## Next Actions

1. **While `expert-v2` trains:**
   - evaluate checkpoints from GCS on a cheap GPU, with the same override;
   - the policy camera and fixed colors, and the cost measurement (step 3, with `expert-v1` driving);
   - the object-selection patch;
   - the `collect` and BC wrappers (passing `hideObjectRot` to the expert);
   - Depth Anything features;
   - RGB policy training with the 3D-summary loss;
   - new configs under the new names.
