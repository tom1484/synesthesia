# Current State

Updated: 2026-10-29

## Current Objective

Two threads:

1. **Visual pretraining, started first at the user's request.** V5 (Theia-style distillation from DINOv2 +
   CLIP into a ViT-Tiny) runs on the pilot images D2p, as a pipeline check
   ([[decisions/0005 Start pretraining with DINOv2 and CLIP]]).
2. **The proposal's main path:** reach the point where the depth-and-tactile PointNet reference (P0)
   exists. That needs R1 (privileged teacher), D0 (its demonstrations), P0 (upstream BC), and the D1
   recorder pilot.

Proposal: [[project/Proposal]]. Experiment list: [[experiments/Experiment Matrix]].

## Active Work

- **V5 on D2p:**
  - Images recorded and pushed; DINOv2 and CLIP caches extracted, uploading to GCS in the background.
  - Encoder training is running: run `20261029-032748-V5-enc-vitt-s0` on `dev`, about 100 min,
    uploading every 10 min.
  - Runs and results: [[experiments/V5 DINOv2 and CLIP distillation]].
- **Image push pending.** The image with the Python 3.11 feature-extraction environment is built
  locally but not pushed: ghcr.io refused the stored Docker credential, and logging in needs the user
  (see Next Actions). `dev` has the same environment installed by hand.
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
  - Tests: 53 CPU tests pass under Python 3.8 (torch 2.3.1) and 3.11 (with transformers).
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

1. **User:** log Docker in to ghcr.io (`gh auth token | docker login ghcr.io -u tom1484 --password-stdin`).
   Then run `gpu image build --push` and commit `infra/docker/IMAGE`.
2. Finish V5 on D2p: training, then a look at the val and test losses, then promote the encoder if
   useful. Push the feature caches to GCS.
3. Choose the axis and the object split for set `C`, and record them as decisions.
4. Estimate the cost of training the privileged teacher on 12–24 GB GPUs, then train it (R1). The smoke
   run gives the baseline: about 1,500 env-steps/s at 512 envs on an RTX 3060. Upstream uses 8192 envs.
5. Patch object selection, collect D0, and train P0 with the upstream trainer, using wrappers that
   redirect outputs. Write `dml.sim.evaluate` with the success definition, and evaluate P0 on held-out
   objects.
6. Record D2 with R1 (or P0) driving and the chosen split. Rerun V5 there, and V0–V2 per the proposal.
