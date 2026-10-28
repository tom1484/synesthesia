# Architecture Overview

Code-derived snapshot, 2026-10-28. This describes what exists. Planned code (`dml/`) is in
[[plans/Experiment Code Layout]]. Module notes: [[architecture/modules/Upstream Task and Distillation]],
[[architecture/modules/Infra Contract]].

## Components

| Component | Location | Role |
| --- | --- | --- |
| Rotation task | `isaacgymenvs/tasks/allegro_arm_morb_axis.py` (+ `tasks/base/vec_task.py`) | Allegro hand on an xArm6 in Isaac Gym; Baoding, wheel-wrench and axis rotation; tactile contacts, cameras, point clouds |
| RL training | `isaacgymenvs/train.py`, `rl_games/`, `cfg/config.yaml`, `cfg/train/AllegroArmMOARPPO.yaml` | PPO privileged ("teacher") policy |
| Teacher→student pipeline | `isaacgymenvs/train_distillation.py`, `distillation/`, `cfg/config_distill.yaml` | `distill.bc_training=collect` saves demonstrations; `=warmup` trains a BC student and evaluates it in simulation |
| Launchers | `scripts/*.sh` | upstream commands per task (`teacher_*`, `collect_*`, `bc_*`) |
| GPU workflow | `infra/` | Vast.ai instances, pinned image, code sync, `train`/`ckpt`/`data` tools, GCS |

## Upstream data flow

```mermaid
flowchart LR
  T["train.py + rl_games PPO<br/>privileged obs"] -->|"nn/*.pth"| C["train_distillation.py<br/>bc_training=collect<br/>distill_collect.py"]
  C -->|"teacher_batch_W_i.pt<br/>(obs, actions, sigmas, pointcloud)"| B["train_distillation.py<br/>bc_training=warmup<br/>distill_bc_warmup.py"]
  B -->|"student .pth"| E["in-sim evaluation<br/>(inside the warmup trainer)"]
  S["Isaac Gym task<br/>allegro_arm_morb_axis.py"] -.-> T
  S -.-> C
  S -.-> E
```

Upstream does not save RGB images, depth images, camera parameters or object poses with
demonstrations. Only the processed point cloud and the observation vector are kept.

## Where code runs

```mermaid
flowchart LR
  L["Mac: git repo (source of truth for code)"] -- "gpu sync-up / sync-down" --> R["Vast instance<br/>/workspace/project"]
  R -- "train (tmux) → /workspace/checkpoints, /workspace/outputs" --> R
  R -- "ckpt push / auto" --> G["GCS experiments/&lt;RUN_ID&gt;/"]
  G -- "data pull" --> R
  R -- "data push" --> GD["GCS datasets/, pretrained/"]
```

Isaac Gym runs only on GPU instances (Python 3.8 image). The Mac has no Isaac Gym.
