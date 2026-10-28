# Experiment Matrix

Maps each experiment in [[project/Proposal]] (§3–4) to its planned config, inputs and status. The
proposal holds the designs; this note doesn't repeat them. When an experiment starts, create
`experiments/<ID> <short name>.md` with the design details, canonical run IDs and results, and link it
here. Code conventions: [[plans/Experiment Code Layout]].

All conditions use the axis task over object set `C` ([[decisions/0002 Axis rotation as the primary task]]),
the same object and trajectory splits, and the same evaluation episodes.

## Prerequisites

| ID | What | Produces | Depends on | Status |
| --- | --- | --- | --- | --- |
| R0 | Fix the axis contact layout; axis teacher smoke on infra | working `teacher_axis` | [[decisions/0003 Pad axis contact slots to 49]] | **done** 2026-10-28: run `20261028-154826-axis-smoke` (x-axis, 512 envs, 50 epochs, exit 0, best reward 0.34 → 16.53) |
| R1 | Privileged teacher RL (axis `<ax>`) | `pretrained/privteacher-axis-<ax>-v1` | R0 | not started |
| D0 | Pilot recording: synchronized RGB + depth, chosen resolution, 1 view | `datasets/axis-<ax>-rgbd-pilot` | R1, `dml.sim` recorder | not started |
| D1 | Main recording + `splits.json` | `datasets/axis-<ax>-rgbd-v1` | D0 checks, object split | not started |

## Visual distillation

| ID | Question | Config | Inputs | Primary outputs | Status |
| --- | --- | --- | --- | --- | --- |
| V0 | What does frozen DINOv2 already give? | `dml/cfg/exp/V0.yaml` | D1, DINOv2 | probe metrics | not started |
| V1 | Do DINOv2 + Depth Anything + measured-depth targets help? | `V1.yaml` (+ teacher ablations) | D1, feature caches | `pretrained/enc-V1-v1`, probes | not started |
| V2 | Does a point-cloud teacher add to V1? (pooled first, local if needed) | `V2.yaml` | D1, `pretrained/pcteacher-…` | `pretrained/enc-V2-v1`, probes | not started |

## Policies

| ID | Question | Config | Inputs | Primary outputs | Status |
| --- | --- | --- | --- | --- | --- |
| P0 | Spatially fused depth reference (upstream `multi-modality-plus`) | `P0.yaml` | D1 | `pretrained/policy-P0-v1`, eval metrics | not started |
| P1 | Cost of moving tactile input to a separate branch, with depth kept (upstream `aug`?) | `P1.yaml` | D1 | eval metrics | not started |
| P2 | RGB + tactile with V0/V1/V2 encoders (frozen, then fine-tuned) | `P2-V0.yaml`, `P2-V1.yaml`, `P2-V2.yaml` | D1, encoders | eval metrics | not started |
| P3 | Add a target matching P0's fused representation to the best P2 | `P3.yaml` | best P2, P0 | eval metrics | not started |
| P4 | Two views; changed camera viewpoints, with and without viewpoint variation in training | `P4-*.yaml` | best RGB policy, two-view recording | eval metrics, inference time | not started |

Order of priority (from the proposal): R0–D1, P0, P1, V0–V2, P2; then P3, P4.

## Metrics recorded by every policy evaluation

Rotation achieved, drops or time to fall, results on held-out objects, and inference time. These are
reported across repeated seeds on a fixed set of episodes.
