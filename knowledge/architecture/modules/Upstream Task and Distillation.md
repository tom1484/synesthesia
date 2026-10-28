# Upstream Task and Distillation

Code-derived, 2026-10-28. Verify against the code before relying on exact offsets.

## Task: `isaacgymenvs/tasks/allegro_arm_morb_axis.py`

- **Object sets** (`task.env.objSet`): `ball` (Baoding), `cross` (`cross4_0` to `cross4_4`), and `C`
  (16 shapes, `set_obj1_regular_block` to `set_obj16_cylinder_axis`). Axis rotation uses `C` with
  `task.env.axis=x|y|z`.
- **Actions:** 22 (6 arm + 16 hand joints).
- **Per-frame observation (85):**
  - joint/proprioceptive block (45),
  - **tactile activations (16)** at offset 45,
  - a 24-d block.
  - Frames are stacked `obs_stack=4`, giving 340.
- **Axis privileged observation** (`full_stack_pointcloud`): adds object state (13) and a 32-d
  per-object shape embedding loaded from `object_pc_embeddings_C_pretrain_mug.pkl`
  (`objSet` + `pc_category`).
- **Critic state** (asymmetric): includes all rigid-body contacts and an object one-hot vector.
- **Student observation** (`is_distillation=True`): the 340-d stacked vector without object state.
- **Contact layout:** the contact observations and `num_states` assume 49 rigid bodies per env (the
  Baoding count). All contact reads go through `padded_contact_forces()`, which zero-pads single-object
  tasks (48 bodies) to 49. See [[decisions/0003 Pad axis contact slots to 49]].
- **Fingertip contacts:** `fingertip_indices` is never filled (an empty list), so `tip_contacts` is
  always empty.
- **Tactile noise and thresholds:** `sensorThresh`, `sensorNoise`, plus per-env random thresholds at
  reset.

## Cameras and point clouds: `tasks/base/vec_task.py`

- **Cameras** are created when `env.observation` contains `rgb`, `depth` or `pointcloud` and
  `task.enableCameraSensors` is true. There is one camera per env.
- **Camera resolution and FOV** come from `cfg/task/AllegroArmMOAR.yaml`: **96×72**, FOV 69.4°.
- **Camera pose** is hard-coded per observation type in `create_camera()`; the `camera.pos/rot` config
  keys are not used there. The stored pose gets ±1 cm noise per env.
- **The depth point cloud** is built from depth plus segmentation, passed through
  `utils/pc_utils.process_robot_pc`, reduced to 512 points with farthest-point sampling, multiplied by
  1 + 0.6% noise, and expressed relative to a palm-center offset.
- **`fetch_imagined_pointcloud`** adds robot points sampled from link meshes, plus tactile points
  (8 per triggered sensor × 16 sensors = 128). It loops over environments in Python.

| `ablation_mode` | Point cloud | Tactile in obs vector | Proposal analogue |
| --- | --- | --- | --- |
| `multi-modality-plus` | 808 = 512 camera + 168 robot + 128 tactile | yes | **P0** |
| `aug` | 680 = camera + robot | yes | likely **P1** (verify) |
| `no-tactile` | 680 | removed (sliced out in BC) | — |
| `no-pc` | none | yes | touch-only |

## Distillation: `distillation/rl_pytorch/rl_pytorch/distill/`

- **`distill_collect.py`** runs the teacher and saves
  `teacher_data_dir/teacher_batch_<worker>_<i>.pt` = `(obs, actions, sigmas, pointcloud)` every 200
  steps. `teacher_data_dir` is a relative path (default `demonstration-baoding`).
- **`distill_bc_warmup.py`** loads those batches and trains the student with BC.
  - The student network comes from rl_games' model builder (`distill.learn.agent_name`).
  - Input shapes are set per `ablation_mode`.
  - `distill.student_logdir` defaults to relative `runs/student/...`.
  - The trainer replaces padded points that equal the negated palm offset before training.

## Patches made so far

- `rl_games/algos_torch/torch_ext.py`: `safe_save` writes `<file>.tmp` and then renames it (infra).
- `isaacgymenvs/tasks/allegro_arm_morb_axis.py`: `padded_contact_forces()` (`# dml:`), which replaces
  14 `contact_tensor.reshape(-1, 49, 3)` sites ([[decisions/0003 Pad axis contact slots to 49]]).
