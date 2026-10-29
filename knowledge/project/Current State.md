# Current State

Updated: 2026-10-28

## Current Objective

Reach the point where the depth-and-tactile PointNet reference (P0) exists and the recorder pilot (D1)
runs. That needs:

- a privileged axis teacher (R1);
- its demonstrations (D0);
- P0, trained with the upstream BC trainer;
- 224 × 224 RGB recorded in sync with P0's inputs.

The first encoder recipes (V0–V2) and the RGB policies (P1, P2) come after that. Proposal:
[[project/Proposal]]. Experiment list: [[experiments/Experiment Matrix]].

## Active Work

- The proposal was revised on 2026-10-28, and the knowledge base was reconciled with it. Experiment IDs
  were reassigned: [[decisions/0004 Plan follows the revised proposal]].
- The code layout for experiments is designed but not built: [[plans/Experiment Code Layout]]
  ([[decisions/0001 Experiment code organization]]).
- The primary task is chosen: [[decisions/0002 Axis rotation as the primary task]].

## Implementation Status

- **Infra: working and validated** (Vast CLI path).
  - The Baoding teacher smoke run trains, checkpoints, uploads and resumes on a fresh instance.
  - Visual RL with camera sensors runs, tested for 3 epochs.
  - The SkyPilot backend is disabled.
  - See `infra/GUIDE.md` and `infra/docs/VALIDATION.md`.
- **Axis teacher: works (R0 done).** Contacts are padded to 49 slots
  ([[decisions/0003 Pad axis contact slots to 49]]). The x-axis smoke run `20261028-154826-axis-smoke`
  (512 envs, 50 epochs on an RTX 3060) exited 0 at about 1,500 env-steps/s, with best reward
  0.34 → 16.53. Checkpoints are in GCS.
- **Upstream distillation, checked in code:** demonstration collection plus offline BC only. There is
  no DAgger and no in-simulation student evaluation, and the success counter never fires for axis
  rotation. See [[architecture/modules/Upstream Task and Distillation]].
- **`dml/` package and `tests/`: not created yet.**
- **Vision dependencies (ViT student, DINOv2, SAM, Depth Anything): not in the image yet.**

## Relevant Research

- [[project/Proposal]]: hypotheses, research questions, the pretraining recipes (V0–V4), the policy
  experiments (P0–P4), and settings.
- No paper notes yet. `papers/` is ready for Robot Synesthesia and Theia notes.

## Open Questions

The ones that block next steps, in order:

1. Which axis.
2. The object split, which is needed before D0, and the patch that restricts and assigns objects.
3. What counts as success, which is needed before any evaluation.
4. Camera rig and RGB resolution.
5. Vision dependencies on Python 3.8.
6. Frozen or fine-tuned encoder during BC, which is needed before P1.

Details: [[project/Open Questions]].

## Next Actions

1. Choose the axis and the object split for set `C`, and record them as decisions.
2. Create the `dml/` skeleton: `paths.py`, `cfg/`, `data/` schema and shards, `stages/` stubs, and the
   CPU tests from the plan's verification criteria.
3. Estimate the cost of training the privileged teacher on 12–24 GB GPUs, then train it (R1). The smoke
   run gives the baseline: about 1,500 env-steps/s at 512 envs on an RTX 3060. Upstream uses 8192 envs.
4. Patch object selection, collect D0, and train P0 with the upstream trainer, using wrappers that
   redirect outputs. Write `dml.sim.evaluate` with the success definition, and evaluate P0 on held-out
   objects.
5. Patch the camera rig for 224 × 224 RGB, and run the D1 pilot to check synchronization, shapes,
   throughput and bytes per step.
6. Get the ViT student running in the image, and set up an environment for teacher extraction.
