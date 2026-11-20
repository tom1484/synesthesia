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

- **Step 2, `expert-v2`: the fix test is next.**
  - The paper's teacher has no object orientation in its input; the released code adds the
    quaternion. Two `# dml:` options exist, untested on a GPU: `task.env.hideObjectRot` and
    `task.env.initRotXRandom`.
  - Plan: short runs of hide alone and hide plus random starts on a 4090, evaluated for turns per
    episode against `expert-v1` at the same epoch. Then the full run on a 4090 at 8,192
    environments (about 26 h), evaluating checkpoints as it trains.
  - The training scripts and configs for the later steps are written while it trains. Nothing that
    needs `expert-v2` starts before it finishes.

## Done so far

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
- **`b3090` and `b4090`** (compute check, 2026-11-20): stopped by their queues, runs in GCS. `b3090`
  (power-capped, PCIe 3 ×4) is not worth reusing; `b4090` may be restarted for the fix test.
- **Spent since 2026-11-19:** about $0.50 of the $50 budget (the compute check).

## Open Questions

In the order they block work ([[project/Open Questions]]):

1. Whether hiding the orientation fixes the two-turn failure.
2. The RGB camera's field of view, colors and recording cost.

## Next Actions

1. **Fix test:** rent a 4090 (check its power limit and PCIe link), run `hideObjectRot` alone and
   with `initRotXRandom` for about 1.5 h each, and evaluate them and `expert-v1` at the same epoch.
2. **Full `expert-v2` run** with the better option, under `queue --stop-instance`.
3. **While it trains:**
   - the policy camera and fixed colors, and the cost measurement (step 3, with `expert-v1` driving);
   - the object-selection patch;
   - the `collect` and BC wrappers;
   - Depth Anything features;
   - RGB policy training with the 3D-summary loss;
   - new configs under the new names.
