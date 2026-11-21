# Upstream Task and Distillation

Code-derived, 2026-10-28. Verify against the code before relying on exact offsets.

## Task: `isaacgymenvs/tasks/allegro_arm_morb_axis.py`

- **Object sets** (`task.env.objSet`): `ball` (Baoding), `cross` (`cross4_0` to `cross4_4`), and `C`
  (16 shapes, `set_obj1_regular_block` to `set_obj16_cylinder_axis`). Axis rotation uses `C` with
  `task.env.axis=x|y|z`.
- **Object assignment:** each environment gets one object, drawn uniformly from the whole set when the
  environment is created (`np.random.randint`), and keeps it for the run. No option restricts the list
  or fixes the assignment. The index is in `object_class_indices` (int64 tensor). Upstream also builds
  `object_class_indices_tensor` from it, then overwrites it with zeros right after
  `super().__init__()`, so that one is always 0. Nothing upstream reads it.
- **Frames:** the task's position tensors (`object_pos`, `fingertip_pos`, root and rigid-body states) are
  in each environment's local frame, the same frame camera poses use. Checked on an instance: every env
  reports its object near (0.63, 0.01, 0.22) at the start, with env origins 1.5 m apart.
- **Actions:** 22 (6 arm + 16 hand joints).
- **Per-frame observation (85):**
  - joint/proprioceptive block (45),
  - **tactile activations (16)** at offset 45,
  - the spin axis repeated 8 times (24).
  - Frames are stacked `obs_stack=4`, giving 340.
- **Tactile activations are binary.**
  - A sensor fires when its contact-force norm reaches a per-env threshold, drawn at reset as
    1.0 + U(0, `sensorThresh`).
  - With probability `latency` a sensor keeps its previous value.
  - An active signal is dropped with probability `sensorNoise`.
- **Axis privileged observation** (`full_stack_pointcloud`): adds object state (13) and a 32-d
  per-object shape embedding loaded from `object_pc_embeddings_C_pretrain_mug.pkl`
  (`objSet` + `pc_category`).
- **Critic state** (asymmetric): includes all rigid-body contacts and an object one-hot vector with one
  entry per object in the set (16 for `C`).
- **Student observation** (`is_distillation=True`): the 340-d stacked vector without object state.
- **Contact layout:** the contact observations and `num_states` assume 49 rigid bodies per env (the
  Baoding count). All contact reads go through `padded_contact_forces()`, which zero-pads single-object
  tasks (48 bodies) to 49. See [[decisions/0003 Pad axis contact slots to 49]].
- **Fingertip contacts:** `fingertip_indices` is never filled (an empty list), so `tip_contacts` is
  always empty.
- **Episode end for set `C`.** An episode ends when any of these happens:
  - the object is more than `fallDistance` (0.10 m) from its target position;
  - its rotation axis deviates by more than 0.4π;
  - its x-coordinate drops below 0.59 m;
  - `episodeLength` (500) steps pass.
- **Success:** the `successes` counter never increments for axis rotation, because a goal reset needs
  `rot_dist > 100`. `consecutive_successes` is therefore always 0. Rotation progress is `spinned_theta`.

## Cameras and point clouds: `tasks/base/vec_task.py`

- **Cameras** are created when `env.observation` contains `rgb`, `depth` or `pointcloud` and
  `task.enableCameraSensors` is true. There is one camera per env.
- **Camera resolution and FOV** come from `cfg/task/AllegroArmMOAR.yaml`: **96×72**, FOV 69.4°.
- **Camera pose** is hard-coded per observation type in `create_camera()`; the `camera.pos/rot` config
  keys are not used there. The stored pose gets ±1 cm noise per env.
- **Cameras can be added from outside.** Upstream creates its camera after `prepare_sim`, so
  `dml.sim.cameras` adds its own RGB sensors to a built task without a patch.
- **Graphics device:** with `legacy_obs=True` and headless, VecTask drops the graphics device unless the
  **top-level** task key `enableCameraSensors` is true. The YAML's `task.task.enableCameraSensors` is a
  different key and doesn't prevent it.
- **Rendering:** Isaac Gym draws the hand and arm links in random colors, different in every env. No
  code sets them, except the viewer-only contact debug coloring.
- **Composing the config outside `train.py`:** it needs Hydra 1.1 rules (`version_base="1.1"`), because
  the defaults list sets `hydra/job_logging` without the `override` keyword.
- **The depth point cloud** is built from depth plus segmentation, passed through
  `utils/pc_utils.process_robot_pc`, reduced to 512 points with farthest-point sampling, multiplied by
  1 + 0.6% noise, and expressed relative to a palm-center offset.
- **`fetch_imagined_pointcloud`** adds robot points sampled from link meshes (8 per link, each in a fixed
  triangle: Open3D's `sample_points_uniformly` assigns triangles by cumulative area, not at random), plus tactile points
  (8 per triggered sensor × 16 sensors = 128). It loops over environments in Python.
- **Each point has 6 channels:** xyz, then a one-hot point type (channel 3 robot, 4 camera, 5 tactile).

| `ablation_mode` | Point cloud | Tactile in obs vector | Role in the plan |
| --- | --- | --- | --- |
| `multi-modality-plus` | 808 = 512 camera + 168 robot + 128 tactile | yes | **`depth-policy`**, the depth-and-touch reference |
| `aug` | 680 = camera + robot | yes | not planned |
| `no-tactile` | 680 | removed (sliced out in BC) | not planned |
| `no-pc` | none | yes | not planned |

## Policy network: `rl_games/algos_torch/network_builder.py` (`A2CBuilder`)

- **MLP:** `cfg/train/AllegroArmMOARPPO.yaml` sets `units: [512, 256, 256]` with ELU. Actor and critic
  share it (`separate: False`), and sigma is a learned, state-independent parameter (`fixed_sigma`).
- **PointNet:** with a dict observation (`obs` + `pointcloud`), the builder adds
  `PointNet(point_channel=6)` from `pointnets.py`.
  - Layers: Linear 6 → 64, GELU, Linear 64 → 256, then max-pool over points. That is 17,088 parameters.
  - Its 256-d output (`pc_encoder`) is concatenated with the observation vector before the MLP.
  - The yaml key `pointnet: small` is not read; the builder hard-codes this PointNet.
- **Input normalization** (`rl_games/algos_torch/models.py`): with a dict observation, only the
  observation vector goes through the running mean/std. The point cloud reaches the PointNet as is.
- **`depth-policy`** is this network on the 340-d student observation and the 808-point cloud. Its
  256-d max-pooled vector is the 3D summary that the `act-3d` RGB policies copy. The expert uses the
  same MLP on its flat observation.
- **The depth policy's inputs outside the BC trainer:** the trainer's padded-point replacement (below)
  exists only in training. Code that runs the depth policy elsewhere should apply it too, so it sees
  inputs like those it was trained on.

## Distillation: `distillation/rl_pytorch/rl_pytorch/distill/`

- **`distill_collect.py`** runs the teacher and saves
  `teacher_data_dir/teacher_batch_<worker>_<i>.pt` = `(obs, actions, sigmas, pointcloud)` every 200
  steps. `teacher_data_dir` is a relative path (default `demonstration-baoding`).
- **`distill_bc_warmup.py`** (`bc_training=warmup`) trains the student with offline BC.
  - The student network comes from rl_games' model builder, with input shapes set per `ablation_mode`.
  - Each iteration loads randomly chosen batch files.
  - The loss is the squared error (L1 with `use_l1`) between the student's action mean and the teacher
    action clamped to [−1, 1], summed over action dimensions.
  - The trainer replaces padded points that equal the negated palm offset before training.
  - It saves `model_bc_<it>.pth` (`model`, `optimizer`, `env_state`) every `save_interval` (50)
    iterations under `distill.student_logdir`, which defaults to relative `runs/student/...`.
  - It creates the Isaac Gym environment but never steps it.
- **Not in the released code:**
  - DAgger (the paper uses BC followed by DAgger).
  - Evaluation of the student in simulation. `test_student` only loads weights and is never called.

## Patches made so far

- `rl_games/algos_torch/torch_ext.py`: `safe_save` writes `<file>.tmp` and then renames it (infra).
- `isaacgymenvs/tasks/allegro_arm_morb_axis.py`: `padded_contact_forces()` (`# dml:`), which replaces
  14 `contact_tensor.reshape(-1, 49, 3)` sites ([[decisions/0003 Pad axis contact slots to 49]]).
- `isaacgymenvs/tasks/allegro_arm_morb_axis.py`: `reset_idx` and `pre_physics_step` without per-env
  GPU syncs (`# dml:`). The patch copies the reset ids to the host once, writes overrides and initial
  poses for all resetting envs at once, keeps a per-env object mass copy (`self.object_mass`) instead of
  reading all masses every step, and reuses the hand's shape properties. The simulation is unchanged:
  `dml/sim/check_resets.py` checks it against upstream's code. 1.44 times upstream's throughput
  ([[experiments/Expert]]).

- `isaacgymenvs/tasks/allegro_arm_morb_axis.py`: optional start rotation about x
  (`task.env.initRotX`, `# dml:`, default 0 = upstream), used in the expert's diagnostic.
  `task.env.initRotXRandom` draws it uniformly in [0, 2π) at every reset instead.
- `isaacgymenvs/tasks/allegro_arm_morb_axis.py`: `task.env.hideObjectRot` (`# dml:`, default False)
  zeros the object's quaternion in the actor's observation (`obj_buf[:, 3:7]`, modes `fspc` and
  `pspc`); the critic's states keep it. Matches the paper's teacher input; the candidate fix for
  `expert-v1`'s two-turn failure ([[experiments/Expert]]).

- `isaacgymenvs/tasks/allegro_arm_morb_axis.py`: `task.env.objectSubset` (object names each env may get)
  and `task.env.objectAssign` (`random`, upstream's draw, or `cycle`); unset keeps upstream.
- `isaacgymenvs/tasks/base/vec_task.py` `create_camera`: `task.env.policyRgb` {width, height, fov} creates
  the RGB policy camera next to each env's depth camera at its exact pose (before the calibration
  noise). Isaac Gym finds image tensors by a global camera index that assumes each env's cameras were
  created together, so cameras added after upstream's read other envs' images.
- `isaacgymenvs/tasks/base/vec_task.py` `apply_randomizations`: honors `color: False`. Upstream repainted
  every hand body with random colors whenever a `color` key existed, the source of the random link
  colors ([[decisions/0010 RGB camera at the depth camera's pose]]).

- `isaacgymenvs/tasks/base/vec_task.py` `fetch_imagined_pointcloud`: `task.env.vectorImaginedPc` samples
  every env at once with `isaacgymenvs/utils/imagined_pc.py` (pure torch). Equal to upstream's loop in
  distribution, not bit for bit; same point order, tip-link transform, touch box and padding, and
  Open3D's fixed triangle per point. Default off; on in `task/axis_x_pc` and the expert-demos wrapper.
  Checked on the live task by `dml.sim.check_imagined_pc`
  ([[decisions/0015 Vectorized point cloud reproduces Open3D's fixed triangles]]).
