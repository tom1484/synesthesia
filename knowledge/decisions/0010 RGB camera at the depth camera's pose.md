# 0010 RGB camera at the depth camera's pose

Date: 2026-11-19. Status: accepted (the user's choice). Resolves most of the camera question in
[[project/Open Questions]].

## Decision

- **The RGB policy sees one 224 × 224 color image** from the same fixed camera position and
  orientation as the depth camera.
  - That pose is set in `create_camera` in `isaacgymenvs/tasks/base/vec_task.py`: position (0.743,
    0.247, 0.413) in the env frame, Euler angles (1.59°, 34.57°, −124.51°) for the axis task. The
    `camera.pos` and `camera.rot` in `cfg/task/AllegroArmMOAR.yaml` are not used.
  - The depth camera renders 96 × 72 with a 69.4° horizontal field of view (a RealSense D435's color
    field of view).
  - Upstream adds 1 cm of noise only to the pose it uses to turn depth into points, imitating
    calibration error. The camera itself sits at the exact pose. The RGB camera does the same.
- **Hand, arm and objects get fixed, realistic colors** in every simulated copy. This replaces Isaac
  Gym's random per-copy link colors, and applies to every image we record: policy images and
  pretraining images.
- **Measure the cost before recording at scale:** simulation steps per second with the RGB camera on,
  and bytes per recorded step.

## Rationale

- **224 × 224 is the standard input size** for vision transformers and for most robotics vision
  encoders.
- **The same viewpoint isolates the modality.** The RGB and depth policies then differ only in color
  against depth, not in what part of the scene they can see.
- **No real-robot experiment is planned,** so color randomization for sim-to-real transfer buys
  nothing. Random link colors would only add variation that the depth policy never sees.

## Settled details (2026-11-20)

- **Field of view:** the depth camera's horizontal 69.4° is kept. The square image covers the depth
  camera's whole view plus a band above and below (`dml/cfg/cameras/policy.yaml`).
- **Colors** (`colors:` in `dml/cfg/config.yaml`): arm white-gray, Allegro links black, fingertips white,
  touch pads dark gray, every object orange (one color for all shapes, so color says nothing about which
  shape is held).
- **Where the camera is created:** with point clouds on (`legacy_obs=False`) upstream creates its depth
  cameras, and Isaac Gym finds image tensors by a global camera index that assumes each env's cameras
  were created together. The policy camera is therefore created inside upstream's camera loop
  (`task.env.policyRgb`, a `# dml:` patch in `vec_task.create_camera`). In legacy mode `dml.sim.cameras`
  creates it.
- **The random link colors** came from an upstream bug: `apply_randomizations` repainted the hand on any
  `color` key, even `color: False`. Patched (`# dml:`) to honor `False`; colors don't affect physics or
  the depth point cloud.
- **Pretraining images** use the same 69.4° for their random viewpoints (one rig, one field of view),
  with the pilot's radius scaled by 0.75 so the hand fills about as much of the frame
  (`dml/cfg/cameras/pretrain_mixed.yaml`).

## Consequences

- Experiment 4 (camera shifts) moves this camera away from its trained pose at evaluation only.
- Half of the pretraining images come from this pose; the other half come from random viewpoints
  around the hand.
- The pilot images (`pretrain-images-pilot`) used random link colors and random viewpoints only, so
  their numbers do not carry over.
