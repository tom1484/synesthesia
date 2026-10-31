# Open Questions

Track unresolved questions whose answers can change the project's direction. Link supporting papers, ideas, experiments, plans, and decisions rather than duplicating them here.

## Active

### What counts as success?

- Why it matters: success is a primary outcome (§3.2), and every evaluation needs the same definition.
- Current evidence:
  - Upstream's `successes` counter never fires for axis rotation, because a goal reset needs
    `rot_dist > 100`. `consecutive_successes` therefore stays 0.
  - An episode ends when the object falls (more than 0.10 m from its target position), its rotation
    axis deviates by more than 0.4π, its x-coordinate drops below 0.59 m, or 500 steps pass.
  - Rotation progress is `spinned_theta`.
- What would resolve it: a definition fixed before P0 is evaluated, for example "reaches 500 steps
  without a fall or deviation", possibly with a minimum total rotation.

### Camera rig and RGB resolution

- Why it matters:
  - The student takes 224 × 224 RGB (§4.1), but the task camera is 96 × 72 and its pose is hard-coded
    per observation type.
  - Rendering 224 × 224 for many environments slows simulation and recording.
  - The teachers expect other inputs: DINOv2 uses patch 14, SAM 1024 × 1024, Depth Anything 518 px.
- Open parts:
  - whether view A shares the depth camera's pose, as a second 224 × 224 camera or one camera for both;
  - where view B goes;
  - the perturbation sizes for evaluation;
  - whether to keep Isaac Gym's random per-env link colors (hand and arm look different in every env)
    or fix realistic ones. Policy cameras would see the same variation.
- Settled for the pilot:
  - Pretraining views come from a look-at rig around the hand: radius 0.30–0.50 m, azimuth ±90° about
    +x, elevation 15–70°, FOV 55° (`dml/cfg/cameras/pretrain_random.yaml`).
  - Teachers get the same 224 × 224 image, unresized.
  - No upstream patch was needed for extra cameras.
- What would resolve the rest: the D1 pilot, measuring throughput and bytes per step.

### Frozen or fine-tuned encoder during behavior cloning?

- Why it matters: the proposal doesn't say. V0 (scratch) can only be trained end to end, so a frozen
  pretrained encoder would differ from V0 in two ways at once.
- Options: fine-tune every encoder end to end, possibly at a lower learning rate; or freeze the
  pretrained encoders and add a frozen-random control next to V0.
- What would resolve it: a decision before the first P1 run.

### How is P0 trained and evaluated?

- Why it matters: P0 is the reference for every gap, and its PointNet feature is P2's target.
- Current evidence:
  - The released `distill_bc_warmup.py` is offline BC only. It has no DAgger, although the paper uses
    BC followed by DAgger.
  - It never evaluates the student in simulation.
  - Whether rl_games' player (`train.py test=True`) can run a student checkpoint is unverified.
- What would resolve it: train P0 with the upstream BC trainer, evaluate it with `dml.sim.evaluate`, and
  decide whether its held-out results are good enough without DAgger.

### PointNet-feature target for P2

- Why it matters: P2 matches the fusion module's output to P0's 256-d max-pooled PointNet feature.
- Open parts:
  - the loss (MSE, cosine, or normalized) and its weight relative to the action loss;
  - whether the target is recorded during collection (D3) or recomputed from the stored point clouds.
    Tactile points are sampled at random every step, so the feature is not a deterministic function of
    the state.
- What would resolve it: the `train_policy` implementation plan, with a small sweep on P2.

### Dataset shard format and size

- Why it matters: 224 × 224 RGB is about 150 KB per view per step uncompressed. With point clouds and
  many environments and steps, recordings can outgrow the 60 GB instance disk.
- What would resolve it: the D1 pilot, measuring bytes per step, plus the `dml/data` implementation plan.

## Resolved

- **Rotation axis:** x only, see [[decisions/0007 Rotate about the x axis]] (2026-10-31).
- **Object split for set `C`:** the pilot split `c-pilot`, one held-out shape per family; R1 trains on
  all 16 shapes, everything the students learn from uses the 12 training shapes, see
  [[decisions/0008 Hold out one shape per family]] (2026-10-31). The object-selection patch is still
  needed before D0.
- **Axis contact-slot fix:** padded to 49, see [[decisions/0003 Pad axis contact slots to 49]]
  (2026-10-28).
- **Whether upstream `aug` matches the first proposal's P1** (depth with tactile in a separate branch):
  moot, because the revised proposal dropped that experiment
  ([[decisions/0004 Plan follows the revised proposal]], 2026-10-28).
- **Vision dependencies on Python 3.8:** teachers run in a separate Python 3.11 environment
  (`python-feat`), and the student ViT is our own code
  ([[decisions/0006 Teachers run in a separate Python 3.11 environment]], 2026-10-28).
