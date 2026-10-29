# Current State

Updated: 2026-10-29

## Current Objective

Two threads:

1. **Visual pretraining, started first at the user's request.** V5 (Theia-style distillation from DINOv2 +
   CLIP into a ViT-Tiny) ran on the pilot images D2p, as a pipeline check
   ([[decisions/0005 Start pretraining with DINOv2 and CLIP]]).
2. **The proposal's main path:** reach the point where the depth-and-tactile PointNet reference (P0)
   exists. That needs R1 (privileged teacher), D0 (its demonstrations), P0 (upstream BC), and the D1
   recorder pilot.

Proposal: [[project/Proposal]]. Experiment list: [[experiments/Experiment Matrix]].

## Active Work

- **V5 on D2p: done** (2026-10-29). Run `20261029-032748-V5-enc-vitt-s0` finished 100 epochs: val main
  0.283, test (held-out shapes) 0.286, flat from about epoch 50. The dataset, both feature caches and
  the run are verified in GCS. Results: [[experiments/V5 DINOv2 and CLIP distillation]].
- **`dev` is stopped** (disk kept, storage still billed). `gpu start dev` brings it back with its caches.
- **W&B integration: built, not yet used online.** `dml.tracking` logs `dml` training curves to W&B
  whenever an API key is installed, and TensorBoard always. Infra installs the key and sets the W&B
  project defaults. It waits for the user's API key ([[architecture/modules/Infra Contract]], W&B).
- **Image push pending.** The image with the Python 3.11 feature-extraction environment is built
  locally. The user has logged Docker in to ghcr.io, but the push can't read that login from the
  agent's session (macOS keychain), so it has to run from the user's terminal. `dev` has the same
  environment installed by hand.
- The proposal was revised on 2026-10-28; experiment IDs were reassigned
  ([[decisions/0004 Plan follows the revised proposal]]).

## Implementation Status

- **Infra: working and validated** (Vast CLI path). See `infra/GUIDE.md` and `infra/docs/VALIDATION.md`.
- **Axis teacher: works (R0 done).** Contacts padded to 49 slots
  ([[decisions/0003 Pad axis contact slots to 49]]). The smoke checkpoint is promoted as
  `pretrained/privteacher-axis-x-smoke` and drives the pilot recordings.
- **`dml/` skeleton: built and tested** ([[plans/Experiment Code Layout]]).
  - Built: data formats (sharded `.npy`, manifests, splits); the simulator image recorder and
    `collect`; DINOv2/CLIP teachers and `extract`; ViT-Tiny/Small with Theia translators and
    `train_encoder`.
  - Stubs: policies, probes, DAgger, evaluation, report.
  - Built since: `dml.tracking` (TensorBoard + W&B), used by `train_encoder`.
  - Tests: 57 pass under Python 3.8 (torch 2.3.1, wandb 0.24.2) and 62 under 3.11 (with transformers).
- **Feature extraction:** a separate Python 3.11 environment, `python-feat`
  ([[decisions/0006 Teachers run in a separate Python 3.11 environment]]).
- **Upstream distillation, checked in code:** collection plus offline BC only. No DAgger, no
  in-simulation student evaluation, and the success counter never fires for axis rotation
  ([[architecture/modules/Upstream Task and Distillation]]).

## Relevant Research

- [[project/Proposal]]: hypotheses, research questions, recipes V0–V4, policy experiments P0–P4.
- [[papers/Theia]]: Theia's recipe as its code implements it, and what V5 changes.

## Open Questions

The ones that block next steps, in order:

1. Which axis.
2. The object split, needed before D0. D2p uses a provisional one.
3. What counts as success, needed before any evaluation.
4. Camera rig and RGB resolution, including Isaac Gym's random link colors.
5. Frozen or fine-tuned encoder during BC, needed before P1.

Details: [[project/Open Questions]].

## Next Actions

1. **User, from a terminal:** `gpu image build --push` (tag `py38-cu121-8a9790f078a1`). Then commit
   `infra/docker/IMAGE`.
2. **User:** save a W&B API key to `~/.config/mlinfra/wandb-key` (one line, mode 600). Then, on the next
   instance start, check `gpu-check` and a short `train_encoder` run online (`infra/docs/VALIDATION.md`,
   W&B).
3. Choose the axis and the object split for set `C`, and record them as decisions.
4. Estimate the cost of training the privileged teacher on 12–24 GB GPUs, then train it (R1). The smoke
   run gives the baseline: about 1,500 env-steps/s at 512 envs on an RTX 3060. Upstream uses 8192 envs.
5. Patch object selection, collect D0, and train P0 with the upstream trainer, using wrappers that
   redirect outputs. Write `dml.sim.evaluate` with the success definition, and evaluate P0 on held-out
   objects.
6. Record D2 with R1 (or P0) driving and the chosen split. Rerun V5 there, and V0–V2 per the proposal.
