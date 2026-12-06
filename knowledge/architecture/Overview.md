# Architecture Overview

Code-derived snapshot, 2026-10-28. This describes what exists. Planned code (`dml/`) is in
[[plans/Experiment Code Layout]]. Module notes: [[architecture/modules/Upstream Task and Distillation]],
[[architecture/modules/Infra Contract]].

## Components

| Component | Location | Role |
| --- | --- | --- |
| Rotation task | `isaacgymenvs/tasks/allegro_arm_morb_axis.py` (+ `tasks/base/vec_task.py`) | Allegro hand on an xArm6 in Isaac Gym; Baoding, wheel-wrench and axis rotation; tactile contacts, cameras, point clouds |
| RL training | `isaacgymenvs/train.py`, `rl_games/`, `cfg/config.yaml`, `cfg/train/AllegroArmMOARPPO.yaml` | PPO privileged ("teacher") policy |
| Teacher→student pipeline | `isaacgymenvs/train_distillation.py`, `distillation/`, `cfg/config_distill.yaml` | `distill.bc_training=collect` saves demonstrations; `=warmup` trains a point-cloud student with offline BC |
| Launchers | `scripts/*.sh` | upstream commands per task (`teacher_*`, `collect_*`, `bc_*`) |
| GPU workflow | `mlinfra.yaml`, `infra/` | ml-infra (separate repo, pinned as the submodule `infra/ml-infra`): Vast.ai instances, code sync, `train`/`ckpt`/`data` tools, GCS; `infra/` holds the pinned image, smoke scripts and `infra/GUIDE.md` |

## Upstream data flow

```mermaid
flowchart LR
  T["train.py + rl_games PPO<br/>privileged obs"] -->|"nn/*.pth"| C["train_distillation.py<br/>bc_training=collect<br/>distill_collect.py"]
  C -->|"teacher_batch_W_i.pt<br/>(obs, actions, sigmas, pointcloud)"| B["train_distillation.py<br/>bc_training=warmup<br/>distill_bc_warmup.py"]
  B --> ST["student checkpoints<br/>model_bc_&lt;it&gt;.pth"]
  S["Isaac Gym task<br/>allegro_arm_morb_axis.py"] -.-> T
  S -.-> C
```

- **What demonstrations keep:** only the processed point cloud and the observation vector. RGB images,
  depth images, camera parameters and object poses are not saved.
- **Missing from the released code:** DAgger and student evaluation in simulation. The BC trainer
  creates the environment but never steps it. Details:
  [[architecture/modules/Upstream Task and Distillation]].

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
