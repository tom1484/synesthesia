"""Field names, dtypes, shapes and units of each dataset kind.

A shape entry of -1 means the size is fixed per dataset but not by the schema
(for example the camera resolution); the writer records the actual shape in
MANIFEST.json. Positions are in the environment's local frame, in metres.
"""
from __future__ import annotations

from typing import Dict, NamedTuple, Tuple

SCHEMA_VERSION = 1


class Field(NamedTuple):
    dtype: str
    shape: Tuple[int, ...]  # per sample
    doc: str


# Pretraining images (D2): one sample per rendered frame. A trajectory is (env_id, episode).
IMAGES: Dict[str, Field] = {
    "rgb": Field("uint8", (-1, -1, 3), "camera image, RGB"),
    "env_id": Field("int32", (), "environment index within the recording run"),
    "episode": Field("int32", (), "per-environment episode counter"),
    "step": Field("int32", (), "simulation step within the episode"),
    "frame": Field("int32", (), "recording round; all environments render once per round"),
    "object_id": Field("int16", (), "index into MANIFEST meta.objects"),
    "object_pos": Field("float32", (3,), "object position"),
    "object_quat": Field("float32", (4,), "object orientation, quaternion xyzw"),
    "fingertip_pos": Field("float32", (-1, 3), "fingertip positions"),
    "dof_pos": Field("float32", (-1,), "arm and hand joint positions, rad"),
    "tactile": Field("uint8", (-1,), "binary tactile activations the policy would see"),
    "cam_pos": Field("float32", (3,), "camera position"),
    "cam_target": Field("float32", (3,), "camera look-at point (up is +z)"),
    "cam_fov": Field("float32", (), "horizontal field of view, degrees"),
}

# Paired data (step 8): one sample per env per recorded step, with the depth policy driving. Everything
# an RGB policy trains on, plus what the analyses need. A trajectory is (env_id, episode).
PAIRED: Dict[str, Field] = {
    "rgb": Field("uint8", (-1, -1, 3), "policy camera image, RGB"),
    "student_obs": Field("float32", (-1,), "upstream's student observation (340: 4 stacked frames of joint "
                                           "positions, 16 touch sensors, rotation axis, previous targets)"),
    "action": Field("float32", (-1,), "the imitation target: the depth policy's action mean, or with "
                                      "collect.labels=expert the expert's"),
    "action_sigma": Field("float32", (-1,), "standard deviation of the policy that gave `action`"),
    "depth_action": Field("float32", (-1,), "with collect.labels=expert: the depth policy's action mean on the "
                                            "same frame (depth labels on the expert's states); omitted otherwise"),
    "summary": Field("float32", (256,), "depth policy's 3D summary (PointNet max-pooled feature), as computed "
                                         "on the recorded step's point cloud (touch points are random)"),
    "pointcloud": Field("float16", (-1, 6), "the depth policy's input cloud (808 x 6), when stored"),
    "env_id": Field("int32", (), "environment index within the recording run"),
    "episode": Field("int32", (), "per-environment episode counter"),
    "step": Field("int32", (), "simulation step within the episode"),
    "object_id": Field("int16", (), "index into MANIFEST meta.objects"),
    "object_pos": Field("float32", (3,), "object position"),
    "object_quat": Field("float32", (4,), "object orientation, quaternion xyzw"),
    "fingertip_pos": Field("float32", (-1, 3), "fingertip positions"),
    "tactile": Field("uint8", (-1,), "binary tactile activations"),
    "cam_pos": Field("float32", (3,), "camera position"),
    "cam_quat": Field("float32", (4,), "camera orientation, quaternion xyzw (gymapi camera convention)"),
    "cam_fov": Field("float32", (), "horizontal field of view, degrees"),
}

# Teacher feature cache: one sample per sample of the source recording, in the same order.
FEATURES: Dict[str, Field] = {
    "tokens": Field("float16", (-1, -1, -1), "spatial patch tokens, (H, W, C)"),
    "cls": Field("float16", (-1,), "class token"),
}

SCHEMAS: Dict[str, Dict[str, Field]] = {"images": IMAGES, "paired": PAIRED, "features": FEATURES}


def shape_matches(shape: Tuple[int, ...], spec: Tuple[int, ...]) -> bool:
    return len(shape) == len(spec) and all(s == d or d == -1 for s, d in zip(shape, spec))
