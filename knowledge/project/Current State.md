# Current State

Updated: 2026-10-28

## Current Objective

Get the axis-rotation pipeline to the point where the D0 pilot can run: a working privileged axis
teacher and synchronized RGB-and-depth recording. The core comparisons (P0, P1, V0–V2, P2) come after
that. Proposal: [[project/Proposal]]. Experiment list: [[experiments/Experiment Matrix]].

## Active Work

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
- **`dml/` package and `tests/`: not created yet.**
- **Vision dependencies (DINOv2, Depth Anything): not in the image yet.**

## Relevant Research

- [[project/Proposal]]: hypotheses, experiments V0–V2 and P0–P4, settings.
- No paper notes yet. `papers/` is ready for Robot Synesthesia and Theia notes.

## Open Questions

The ones that block next steps, in order:

1. Which axis.
2. The object split.
3. RGB resolution.
4. Vision dependencies on Python 3.8.

Details: [[project/Open Questions]].

## Next Actions

1. Choose the axis and the object split for set `C`, and record them as decisions.
2. Create the `dml/` skeleton: `paths.py`, `cfg/`, `data/` schema and shards, `stages/` stubs, and the
   CPU tests from the plan's verification criteria.
3. Estimate the cost of training the privileged teacher on 12–24 GB GPUs, then train it (R1). The smoke
   run gives the baseline: about 1,500 env-steps/s at 512 envs on an RTX 3060. Upstream uses 8192 envs.
4. Add the vision dependencies to the image (relock, rebuild) or choose the separate-environment route.
5. Run the D0 pilot recording and check synchronization, shapes, resolution, throughput and bytes per step.
