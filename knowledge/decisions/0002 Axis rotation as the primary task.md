# 0002 Axis rotation as the primary task

Date: 2026-10-28. Status: accepted. Open details: [[project/Open Questions]] (which axis, contact-slot
fix, object split).

## Decision

The pilot and the main experiments use upstream's three-axis rotation task (`task.env.objSet=C`,
`task.env.axis=x|y|z`, `observationType=full_stack_pointcloud`) rather than Baoding or wheel-wrench.

## Rationale

- **Held-out shapes are central to the proposal.** The research questions and V2's expected benefit
  are about held-out object shapes. Object set `C` has 16 shapes (`set_obj1` to `set_obj16`: blocks,
  thin blocks, cylinders, irregular blocks), so a real shape split is possible.
- **The privileged teacher has to be trained anyway.** The repo ships no teacher checkpoints, so the
  cost of fixing the axis task is small compared with that training.

## Consequences

- **Upstream `teacher_axis.sh` crashes on its first step.** `allegro_arm_morb_axis.py` hard-codes
  49 rigid bodies per environment (the Baoding count); the axis task has 48. The fix changes the
  privileged observation (48 slots, or pad to 49) and has to be decided before teacher training.
- **The privileged observation includes per-object shape embeddings**
  (`object_pc_embeddings_C_pretrain_mug.pkl`), and the critic state includes an object one-hot vector.
  How held-out objects interact with these has to be settled when the split is chosen.
- **Only Baoding has been validated on the infra.** Axis needs a new smoke run after the fix.

## Rejected alternatives

- **Baoding:** the only teacher validated on the infra, but it uses only balls, so no held-out shapes.
- **Wheel-wrench (`cross`):** only 5 variants of one shape family, and not yet run on the infra.
