# 0012 Expert does not see the object's orientation

Date: 2026-11-20. Status: accepted (the user approved the full run after seeing the fix test).
Resolves the two-turn failure of `expert-v1` ([[experiments/Expert]], Per-step diagnostic and Fix test).

## Decision

- `expert-v2` and every later use of it run with `task.env.hideObjectRot=True` (a `# dml:` patch in
  `allegro_arm_morb_axis.py`): the object's quaternion is zeroed in the actor's observation. The
  critic's states keep it. Start orientations stay upstream's (identity).
- Every stage that runs the expert must pass the same option. `dml/cfg/driver/expert_v2.yaml` carries it
  in `upstream:`, which `evaluate` and `collect` append; the upstream collection wrapper takes it as an
  extra override.

## Why

- **The paper's teacher has no orientation input.** Robot Synesthesia §IV-C1 lists the hand's joints,
  binary touch, the rotation axis, previous targets, and the object's position, velocity, angular
  velocity and shape embedding. The released code adds the quaternion.
- **The quaternion caused the failure.** Training episodes all start at identity; after two turns the
  observed quaternion returns to that value and `expert-v1` stalls.
- **It works:** after 1,300 PPO epochs, 4.66 turns per episode, CRR 512 and 38.5 s survival, against
  `expert-v1`'s 0.96 turns at the same epoch and 1.77 after all 20,100.
- The depth and RGB policies never see orientation either, so an expert that does without it is
  easier for them to imitate.

## Alternatives rejected

- **Random start angles about x (`initRotXRandom`) on top of hiding:** 3.35 turns at 1,300 epochs against
  4.66 (one seed each, consistent at 600 epochs too). The option stays in the code, off.
- **A sign-free orientation input** (e.g. two rotation-matrix columns): still a repeating input after
  each full turn, and not what the paper's teacher used.
- **Random starts with the quaternion kept:** the policy would still need to learn that q and −q are the
  same orientation, and every turn still repeats the input.
