# Open Questions

Track unresolved questions whose answers can change the project's direction. Link supporting papers, ideas, experiments, plans, and decisions rather than duplicating them here.

## Active

### Axis contact-slot fix: 48 slots or pad to 49?

- Why it matters: it blocks all axis teacher training (R0), and it fixes the shape of the privileged
  observation and critic state for the rest of the project.
- Current evidence: `allegro_arm_morb_axis.py` hard-codes 49 bodies (the Baoding count); the axis task
  has 48. The crash is recorded in `infra/docs/VALIDATION.md`. There are no released checkpoints, so
  neither option has to stay compatible with old weights.
- What would resolve it: a choice, then an axis teacher smoke run that trains without errors.
- Related notes: [[decisions/0002 Axis rotation as the primary task]], [[architecture/modules/Upstream Task and Distillation]].

### Which rotation axis (x, y, z), and how many?

- Why it matters: each axis needs its own privileged teacher and its own dataset.
- Current evidence: upstream trains each axis separately (`scripts/teacher_axis.sh … task.env.axis=…`).
- What would resolve it: a cost estimate for one teacher on the available GPUs, plus which axis gives
  the hardest object–finger configurations.

### Object split for set `C` (16 shapes)

- Why it matters: held-out shapes are the main test of the V2 and P2 hypotheses. The split must be
  fixed before teacher features are computed.
- Current evidence: the privileged actor receives a per-object shape embedding
  (`object_pc_embeddings_C_pretrain_mug.pkl`), and the critic receives an object one-hot vector. It is
  unclear whether the teacher (and its demonstrations) may see the held-out shapes.
- What would resolve it: a chosen held-out set (for example, one or two shapes per family) and a rule
  for what the teacher may see.

### RGB render resolution

- Why it matters: the task camera is 96×72, which gives DINOv2 (patch 14) only about 6×5 tokens.
  Higher resolution slows simulation and recording.
- What would resolve it: the D0 pilot, measuring throughput and feature quality at two or three
  resolutions from the same camera.

### Vision dependencies on Python 3.8

- Why it matters: DINOv2 and Depth Anything have to run in the pinned Python 3.8 image, at least for
  V0/P2 evaluation inside the simulator.
- Options: pin `transformers`/`timm` versions that still ship Python 3.8 support; vendor the model code;
  or run offline extraction in a separate environment and keep only the student encoder in the sim
  image.
- Related: [[architecture/modules/Infra Contract]] (how to change the image).

### P0/P1: reuse the upstream BC trainer or reimplement in `dml/policies`?

- Why it matters: P0–P3 must share the policy head, data and evaluation to be comparable. The upstream
  `aug` mode appears to match P1 already, but this hasn't been checked.
- What would resolve it: run upstream `multi-modality-plus` and `aug` once as references, then confirm
  that a `dml` reimplementation matches them within seed variation.

### Dataset shard format and size

- Why it matters: RGB, depth and segmentation for many environments and steps can outgrow the 60 GB
  instance disk.
- What would resolve it: the D0 pilot, measuring bytes per step, plus the `dml/data` implementation plan.
