# Current State

Updated: 2026-11-02

## Current Objective

Two threads:

1. **Visual pretraining, started first at the user's request.** V5 (Theia-style distillation from DINOv2 +
   CLIP into a ViT-Tiny) ran on the pilot images D2p, as a pipeline check
   ([[decisions/0005 Start pretraining with DINOv2 and CLIP]]).
2. **The proposal's main path:** reach the point where the depth-and-tactile PointNet reference (P0)
   exists. That needs R1 (privileged teacher), D0 (its demonstrations), P0 (upstream BC), and the D1
   recorder pilot. Axis x and split `c-pilot` were chosen on 2026-10-31
   ([[decisions/0007 Rotate about the x axis]], [[decisions/0008 Hold out one shape per family]]).

Proposal: [[project/Proposal]]. Experiment list: [[experiments/Experiment Matrix]].

## Active Work

- **V5 on D2p: done** (2026-10-29). Run `20261029-032748-V5-enc-vitt-s0` finished 100 epochs: val main
  0.283, test (held-out shapes) 0.286, flat from about epoch 50. The dataset, both feature caches and
  the run are verified in GCS. Results: [[experiments/V5 DINOv2 and CLIP distillation]].
  - Repeated on 2026-10-30 to watch it on W&B (`20261030-011801-V5-enc-vitt-s0`): every number is
    identical, so training on this setup is deterministic and only new seeds measure variance.
  - Seeds 1 and 2 (2026-10-30, `20261030-040609-V5-enc-vitt-s1`, `20261030-054453-V5-enc-vitt-s2`):
    final val main 0.2839 ± 0.0005 over seeds 0–2, test 0.2866 ± 0.0005; the test–val gap (0.0027)
    holds in every seed; best epochs 65, 81, 67 are noise. Recipe differences under about 0.002 on
    this loss need more than one seed each.
- **R1 cost estimate and reset patch: done** (2026-11-01, [[experiments/R1 Privileged teacher]]).
  - The first estimate (instance `r1`, 6,235 env-steps/s at 8192 envs, about 117 h) was slow mostly
    because of `r1`'s host CPU, a 2016 Xeon. Upstream's code runs at 15,627 env-steps/s on a 3090 with
    an i7-13700K (instance `r1b`).
  - Profiled with py-spy: `reset_idx` took 32% of the main thread. Patched (`ea47373`, `# dml:` in the
    axis task): 22,533 env-steps/s on `r1b`, GPU 92% busy. Upstream's full budget (2.63 B steps)
    now takes about 32.5 h, about $8.40.
  - The patch leaves the simulation identical: `dml/sim/check_resets.py` compares it with upstream's
    code from the same state (PASS, `20261101-051242-R1-check-resets`).
  - The GPU now sets the pace, so pick a 3090 or faster with a fast CPU; `gpu list` shows CPU models.
- **R1 full run: running** (started 2026-11-01 17:13Z on `r1b`, run `20261101-171330-R1-full`,
  queue `r1-full`, commit `4bb3074`; W&B
  https://wandb.ai/cchen3011-georgia-institute-of-technology/dml-final/runs/buh4poft).
  - Upstream's settings (`scripts/teacher_axis.sh`, 20,100 epochs) with the reset patch. The first
    198 epochs took 20 minutes (6.2 s each), so about 34.5 h in all (ends around 2026-11-03 03:45Z),
    about $8.90.
  - `queue --ckpt-auto 600 --stop-instance`: uploads to GCS every 10 minutes, stops `r1b` when done.
  - rl_games keeps the best-reward checkpoint at `nn/x-axis*.pth` (overwritten on each new best)
    and a `last_*_ep_<N>_rew_<R>.pth` every 100 epochs that isn't a best.
  - To end early once the reward plateaus: `train stop 20261101-171330-R1-full` on `r1b`. The queue
    then uploads and stops the instance.
- **`r1b` is the only instance** (RTX 3090 + i7-13700K, Colorado, $0.258/hr, Vast ID 58616953;
  running R1). `dev` and `r1` were destroyed on 2026-11-01 at the user's request: their GPUs had
  been rented by others, and their runs and the datasets are in GCS.
  - Trap: after the seed queue finished (2026-10-30 07:23Z) `dev` idled 37 h (about $3.25), because the
    agent's local watcher, which was to stop it, ended with the agent session. Fixed 2026-10-31:
    `queue --stop-instance` (`infra/remote/bin/queue`) runs jobs one after another and then stops the
    instance from the instance itself; tested on `dev` (`infra/docs/VALIDATION.md`). Use it for any
    unattended run.
- **Shared on GitHub** (2026-11-02): private `origin` `git@github.com:tom1484/synesthesia.git`, `main`
  pushed. Collaborators work with their own logins on the owner's Vast team, bucket and W&B team. The
  steps for both sides are in `infra/GUIDE.md` (Collaborators); `gpu gcs-setup --key-only` makes a
  collaborator's own bucket-only key. Untested with a real second account so far.
  - Waiting on the owner: create the Vast team, check the W&B plan allows invites, then add each
    collaborator (GitHub, two GCS permissions, Vast and W&B invites).
- **W&B in use** (2026-10-30). `dml.tracking` logs `dml` training curves to W&B whenever an API key is
  installed, and TensorBoard always. Runs go to `cchen3011-georgia-institute-of-technology/dml-final`.
  Upstream training logs to W&B with `wandb_project=dml-final wandb_name={RUN_ID}` (R1, 2026-11-01).
  Not yet tried: resuming a W&B run ([[architecture/modules/Infra Contract]], W&B).
- **Image pushed** (2026-10-29): `py38-cu121-8a9790f078a1`, with the Python 3.11 feature-extraction
  environment, is pinned in `infra/docker/IMAGE`; new instances get it. Pushes run from the user's
  terminal: the agent's session can't read the Docker login from the macOS keychain.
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

1. What counts as success, needed before any evaluation.
2. Camera rig and RGB resolution, including Isaac Gym's random link colors.
3. Frozen or fine-tuned encoder during BC, needed before P1.

Details: [[project/Open Questions]].

## Next Actions

1. R1 is training on `r1b` (see above). Check the W&B reward curve; when it ends, pull the best
   checkpoint from GCS and record the result in [[experiments/R1 Privileged teacher]].
2. Patch object selection, collect D0, and train P0 with the upstream trainer, using wrappers that
   redirect outputs. Write `dml.sim.evaluate` with the success definition, and evaluate P0 on held-out
   objects.
3. Record D2 with R1 (or P0) driving and the chosen split. Rerun V5 there, and V0–V2 per the proposal.
