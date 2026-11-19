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

## Open details

- **Field of view:** the depth camera's image is 4:3, the RGB image square. Settle whether the RGB
  camera keeps its horizontal field of view or the area it covers, when the camera is implemented.
- **The exact colors,** chosen when the camera is implemented and recorded in its config.

## Consequences

- Experiment 4 (camera shifts) moves this camera away from its trained pose at evaluation only.
- Half of the pretraining images come from this pose; the other half come from random viewpoints
  around the hand.
- The pilot images (`pretrain-images-pilot`) used random link colors and random viewpoints only, so
  their numbers do not carry over.
