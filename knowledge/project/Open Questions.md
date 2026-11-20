# Open Questions

Unresolved questions whose answers can change what we run. Steps refer to [[experiments/Experiment Plan]].
Link evidence rather than copying it here.

## Active

### How fast can point-cloud mode record? (steps 4, 5, 8)

- **Why it matters:** `expert-demos`, `paired-data` and the depth policy's evaluation all need the
  depth policy's 808-point cloud. Recording speed sets the dataset sizes and days of GPU time.
- **Evidence** (`20261120-09*-cost_camera_*`, RTX 3090 with i7-12700KF):
  - 175 env-steps/s at 256 envs, 134 at 64. The RGB camera adds about 10% (159).
  - Without point clouds, 1,957 at 256 envs and 5,866 at 1,024.
  - The paper's 5.12 M demonstrations would take about 8 h.
  - Cause: upstream's per-env Open3D loop in `fetch_imagined_pointcloud`.
- **Planned:** vectorize it on the GPU (Current State has the spec), check it statistically against
  upstream, re-measure.
- **Storage:**
  - upstream `.pt` files are about 20 KB per transition (float32 points), so 5.12 M is about 100 GB;
  - RGB is about 23 KB per frame with zlib, 150 KB raw;
  - downloads from GCS to Vast cost about $0.12/GB, so record and train on one machine.

### When should `expert-v2` stop? (step 2)

- Training reward has been about 900–1,000 since epoch ~3,700 of 20,100 (`expert-v1` ended at 205).
- **What would resolve it:** paper-protocol evaluations of a few checkpoints (turns, CRR, survival). The
  user decides on an early stop.

### Does upstream's BC trainer give a good enough depth policy? (step 5)

- **Why it matters:** the depth policy is the reference for every gap, and its 3D summary is the
  `act-3d` target.
- **Evidence:**
  - The released `distill_bc_warmup.py` only copies recorded actions. The paper also used correction
    rounds, which are out of scope ([[decisions/0009 Plan follows the paper plan]]).
  - The trainer never evaluates the student in simulation. Whether rl_games' player can run a student
    checkpoint is unverified.
- **What would resolve it:** train it, evaluate it with `dml.stages.evaluate`, and compare it with
  the expert.

### The 3D-summary loss weight (step 9)

- **Why it matters:** too small and `act-3d` equals `act`; too large and it can hurt the actions.
- **Settled:** cosine distance plus a small squared error, against the summary stored during recording
  (the touch points are random each step, so it can't be recomputed exactly).
- **What would resolve it:** a short sweep with `enc-dino` on training shapes, then a fixed weight for
  every run.

## Resolved

- **RGB camera field of view and colors:** [[decisions/0010 RGB camera at the depth camera's pose]],
  settled details (2026-11-20).
- **RGB policy compression and fusion layers:** [[decisions/0013 RGB policy layers and the 3D-summary loss]]
  (2026-11-20).
- **How to stop the expert failing after two turns:** hide the object's quaternion from the actor
  (`task.env.hideObjectRot=True`), as in the paper's teacher input
  ([[decisions/0012 Expert does not see the object's orientation]]). 4.66 turns per episode after
  1,300 epochs against `expert-v1`'s 0.96 ([[experiments/Expert]], Fix test, 2026-11-20).
- **Can expert training run faster for the same money?** Not by more environments or CPU: the GPU's
  physics is the limit. A 4090 is 1.25 times faster for 1.4 times the cost of a good 3090; step 2
  uses it and stops early on evaluation ([[experiments/Expert]], Compute check, 2026-11-20).
- **What counts as success:** [[decisions/0011 Success and the main metric]] (2026-11-19).
- **Camera rig and resolution:** [[decisions/0010 RGB camera at the depth camera's pose]] (2026-11-19).
- **Frozen or fine-tuned encoder:** both, as Experiment 3 of [[project/Paper Plan]] (2026-11-19).
- **Rotation axis:** x, [[decisions/0007 Rotate about the x axis]] (2026-10-31).
- **Object split:** one held-out shape per family, [[decisions/0008 Hold out one shape per family]]
  (2026-10-31).
- **Axis contact-slot fix:** padded to 49, [[decisions/0003 Pad axis contact slots to 49]] (2026-10-28).
- **Vision models on Python 3.8:** they run in a separate Python 3.11 environment,
  [[decisions/0006 Teachers run in a separate Python 3.11 environment]] (2026-10-28).
