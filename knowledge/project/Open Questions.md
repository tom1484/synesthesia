# Open Questions

Unresolved questions whose answers can change what we run. Steps refer to [[experiments/Experiment Plan]].
Link evidence rather than copying it here.

## Active

### Does hiding the orientation fix the two-turn failure? (step 2)

- **Why it matters:** `expert-v1` ends episodes after about two turns, so its demonstrations would
  never show longer rotation. Every later step inherits the expert's behavior.
- **Evidence:**
  - The policy reads the object's orientation as a raw quaternion, every training episode starts
    at the same orientation, and after two turns the observation returns to its start value
    ([[experiments/Expert]], Per-step diagnostic).
  - The paper's teacher input (§IV-C1) has no orientation; the released code adds it
    ([[experiments/Expert]], Next: `expert-v2`).
- **Candidates:** `hideObjectRot` (the paper's input), alone or with `initRotXRandom`.
- **What would resolve it:** a short run of each, evaluated for turns per episode against
  `expert-v1` at the same epoch.

### RGB camera details and recording cost (step 3)

- **Why it matters:** recording speed and bytes per step set the size of `pretrain-images` and
  `paired-data`. 224 × 224 RGB is about 150 KB per image uncompressed, and an instance disk holds 60 GB.
- **Settled:** 224 × 224 at the depth camera's pose, with fixed realistic colors
  ([[decisions/0010 RGB camera at the depth camera's pose]]).
- **Open:**
  - the field of view (the depth image is 4:3, the RGB image square);
  - the exact colors;
  - speed with the camera and the point clouds both on (upstream builds hand and touch points in a
    per-environment Python loop);
  - the shard format and compression.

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

### The RGB policy's compression and fusion layers (step 9)

- **Why it matters:** the paper plan fixes the sizes (patch features → 256; fusion → 256), not the
  layers. They are the same in every condition, but they have to be chosen before the first run.
- **Open:**
  - how the patch features become 256 numbers (pooling then a linear layer, or attention pooling);
  - the fusion module's layers;
  - whether these stay trainable when the encoder is frozen (planned: yes, only the encoder is frozen).

### The 3D-summary loss weight (step 9)

- **Why it matters:** too small and `act-3d` equals `act`; too large and it can hurt the actions.
- **Settled:** cosine distance plus a small squared error, against the summary stored during recording
  (the touch points are random each step, so it can't be recomputed exactly).
- **What would resolve it:** a short sweep with `enc-dino` on training shapes, then a fixed weight for
  every run.

## Resolved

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
