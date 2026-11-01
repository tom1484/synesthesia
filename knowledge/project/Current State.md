# Current State

Updated: 2026-10-31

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
- **R1 cost estimate: done** (2026-11-01, [[experiments/R1 Privileged teacher]]). On a rented RTX 3090
  (instance `r1`, now stopped by its own queue), upstream's settings run at 6,235 env-steps/s with
  8192 envs and 8.4 GB of GPU memory. Upstream's full budget (2.63 B steps) would take about 117 h,
  about $25.
  - The GPU was idle about 90% of the time. The likely bottleneck is `reset_idx`'s per-env Python
    loops, which aren't profiled yet. Throughput rose as episodes lengthened, so 117 h is probably high.
  - 8192 envs fit in 12 GB, so a 3060 may be as fast at 40% of the price.
  - Waiting on the user: profile and vectorize the resets first, or start R1 as is.
- **`dev` is stopped** (2026-10-31; disk kept, storage still billed). Its RTX 3060 was rented by someone
  else while stopped: `gpu start dev` got "Required resources are currently unavailable, state change
  queued". The queued start was cancelled (`vastai stop instance`) so `dev` can't come up unwatched.
  `gpu start dev` brings it back, with its caches, once the GPU is free.
  - Trap: after the seed queue finished (2026-10-30 07:23Z) `dev` idled 37 h (about $3.25), because the
    agent's local watcher, which was to stop it, ended with the agent session. Fixed 2026-10-31:
    `queue --stop-instance` (`infra/remote/bin/queue`) runs jobs one after another and then stops the
    instance from the instance itself; tested on `dev` (`infra/docs/VALIDATION.md`). Use it for any
    unattended run.
- **W&B in use** (2026-10-30). `dml.tracking` logs `dml` training curves to W&B whenever an API key is
  installed, and TensorBoard always. Runs go to `cchen3011-georgia-institute-of-technology/dml-final`.
  Not yet tried: resuming a W&B run, and upstream training with the W&B flags
  ([[architecture/modules/Infra Contract]], W&B).
- **Image pushed** (2026-10-29): `py38-cu121-8a9790f078a1`, with the Python 3.11 feature-extraction
  environment, is pinned in `infra/docker/IMAGE`; new instances get it. `dev` runs the previous image
  with the same environment installed by hand. Pushes run from the user's terminal: the agent's
  session can't read the Docker login from the macOS keychain.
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

1. Train R1 (x axis, all 16 shapes, upstream's settings). Possibly first profile it and vectorize
   `reset_idx`; see the options in [[experiments/R1 Privileged teacher]].
2. Patch object selection, collect D0, and train P0 with the upstream trainer, using wrappers that
   redirect outputs. Write `dml.sim.evaluate` with the success definition, and evaluate P0 on held-out
   objects.
3. Record D2 with R1 (or P0) driving and the chosen split. Rerun V5 there, and V0–V2 per the proposal.
