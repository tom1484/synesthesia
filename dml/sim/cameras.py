"""RGB camera rigs added to an already-built task, without patching upstream.

Upstream creates its own depth camera after `prepare_sim`, so sensors can be added
at that point; these are independent of upstream's observation pipeline. The task
must keep its graphics device: with `legacy_obs=True` and headless, that needs the
top-level task key `enableCameraSensors: True` (override `+task.enableCameraSensors=True`).
Poses are in each environment's local frame, set with look-at (up is +z).
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from isaacgym import gymapi, gymtorch

import torch


def policy_rgb_overrides(cam: Any) -> list:
    """Upstream overrides that create the policy camera inside upstream's camera loop (pc mode)."""
    return [f"task.env.policyRgb.width={cam.width}", f"task.env.policyRgb.height={cam.height}",
            f"task.env.policyRgb.fov={cam.fov}"]


def make_rig(task: Any, cam: Any) -> "RgbRig":
    """The policy-camera rig for `task`: upstream's own (adopted) when upstream has cameras, else new."""
    if getattr(task, "policy_rgb_handles", None):
        return RgbRig.adopt(task)
    if not task.cfg["env"]["legacy_obs"]:
        raise RuntimeError("upstream has cameras (legacy_obs=False): add policy_rgb_overrides(cameras)")
    return RgbRig(task, cam.width, cam.height, cam.fov)


class RgbRig:
    """One RGB camera per environment."""

    def __init__(self, task: Any, width: int, height: int, fov: float):
        self.task, self.gym, self.sim = task, task.gym, task.sim
        if task.graphics_device_id < 0:
            raise RuntimeError("the task has no graphics device; set +task.enableCameraSensors=True")
        props = gymapi.CameraProperties()
        props.width, props.height = width, height
        props.horizontal_fov = fov
        props.enable_tensors = True
        self.width, self.height, self.fov = width, height, fov
        self.handles, self.images = [], []
        for env in task.envs:
            handle = self.gym.create_camera_sensor(env, props)
            if handle < 0:
                raise RuntimeError("create_camera_sensor failed")
            tensor = self.gym.get_camera_image_gpu_tensor(self.sim, env, handle, gymapi.IMAGE_COLOR)
            self.handles.append(handle)
            self.images.append(gymtorch.wrap_tensor(tensor))  # (H, W, 4) uint8 RGBA, refreshed on render

    @classmethod
    def adopt(cls, task: Any) -> "RgbRig":
        """The policy cameras upstream created next to its depth cameras (task.env.policyRgb, a `# dml:`
        patch in vec_task.create_camera). Needed whenever upstream has cameras (legacy_obs=False): Isaac
        Gym looks images up by a global camera index that assumes each env's cameras were created
        together, so cameras added afterwards read other cameras' images. Upstream renders every camera
        after each step, so capture() only reads the images."""
        rig = cls.__new__(cls)
        rig.task, rig.gym, rig.sim = task, task.gym, task.sim
        rig.handles, rig.images = list(task.policy_rgb_handles), list(task.policy_rgb_images)
        if not rig.handles:
            raise RuntimeError("the task has no policy cameras; set task.env.policyRgb.width/height")
        prgb = task.cfg["env"]["policyRgb"]
        rig.width, rig.height, rig.fov = int(prgb["width"]), int(prgb["height"]), float(prgb["fov"])
        rig.rendered_by_task = True
        return rig

    def _envs(self, env_ids):
        ids = range(len(self.handles)) if env_ids is None else env_ids
        return [(self.task.envs[i], self.handles[i]) for i in ids]

    def place(self, positions: np.ndarray, targets: np.ndarray, env_ids=None) -> None:
        """Look-at placement (up is +z), for every env or those in `env_ids` (rows in that order)."""
        for (env, handle), p, t in zip(self._envs(env_ids), positions, targets):
            self.gym.set_camera_location(handle, env, gymapi.Vec3(*map(float, p)), gymapi.Vec3(*map(float, t)))

    def set_transforms(self, positions: np.ndarray, quats_xyzw: np.ndarray, env_ids=None) -> None:
        """Place cameras at a position and orientation (gymapi camera convention: the camera looks along
        its local +x with +z up, as upstream's depth camera), for every env or those in `env_ids`."""
        for (env, handle), p, q in zip(self._envs(env_ids), positions, quats_xyzw):
            t = gymapi.Transform(gymapi.Vec3(*map(float, p)), gymapi.Quat(*map(float, q)))
            self.gym.set_camera_transform(handle, env, t)

    def capture(self) -> torch.Tensor:
        """Render every camera; returns uint8 (num_envs, H, W, 3) on the sim device."""
        # Same sequence as upstream's VecTask.fetch_camera_observations, which already rendered the
        # adopted cameras at the end of the last step.
        if not getattr(self, "rendered_by_task", False):
            self.gym.step_graphics(self.sim)
            self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)
        rgb = torch.stack([image[..., :3] for image in self.images])  # copies before access ends
        self.gym.end_access_image_tensors(self.sim)
        noise = getattr(self.task, "dml_noise", None)  # perception noise at evaluation (dml.noise)
        if noise is not None:
            rgb = noise.rgb(rgb, getattr(self.task, "progress_buf", None))
        return rgb


def sample_viewpoints(n: int, rng: np.random.Generator, target: Sequence[float], target_jitter: float,
                      radius: Tuple[float, float], azimuth: Tuple[float, float],
                      elevation: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Camera positions on a spherical shell around a jittered look-at point.

    Azimuth is in degrees about +z with 0 along +x (beyond the hand, facing back
    toward the arm base); elevation is above the horizontal plane.
    """
    targets = np.asarray(target, np.float64)[None] + rng.uniform(-target_jitter, target_jitter, size=(n, 3))
    r = rng.uniform(*radius, size=n)
    az = np.radians(rng.uniform(*azimuth, size=n))
    el = np.radians(rng.uniform(*elevation, size=n))
    offsets = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1) * r[:, None]
    return (targets + offsets).astype(np.float32), targets.astype(np.float32)


# Upstream's depth camera for the axis task (isaacgymenvs/tasks/base/vec_task.py, create_camera):
# env-frame position (m) and Euler angles (degrees) for gymapi.Quat.from_euler_zyx.
DEPTH_CAMERA_POS = (0.74333504, 0.24734959, 0.41341816)
DEPTH_CAMERA_EULER_ZYX_DEG = (1.59006776, 34.56966209, -124.50969204)
DEPTH_CAMERA_HFOV_DEG = 69.4


def _quat_xyzw(q: "gymapi.Quat") -> np.ndarray:
    return np.array([q.x, q.y, q.z, q.w], np.float64)


def _axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([axis * np.sin(angle / 2), [np.cos(angle / 2)]])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def policy_camera_poses(n: int, shift_m: float = 0.0, turn_deg: float = 0.0,
                        rng: np.random.Generator = None) -> Tuple[np.ndarray, np.ndarray]:
    """The policy camera's pose in each env: the depth camera's exact pose (decision 0010), or, for the
    camera-shift experiment, moved `shift_m` metres along a random direction and turned `turn_deg`
    degrees about a random axis through the camera (a fresh direction and axis per env).
    Returns positions (n, 3) and quaternions (n, 4, xyzw), in the env frame."""
    q0 = _quat_xyzw(gymapi.Quat.from_euler_zyx(*np.radians(DEPTH_CAMERA_EULER_ZYX_DEG)))
    pos = np.tile(np.asarray(DEPTH_CAMERA_POS, np.float64), (n, 1))
    quat = np.tile(q0, (n, 1))
    if shift_m or turn_deg:
        rng = rng if rng is not None else np.random.default_rng(0)
        for i in range(n):
            if shift_m:
                d = rng.normal(size=3)
                pos[i] += shift_m * d / np.linalg.norm(d)
            if turn_deg:
                quat[i] = _quat_mul(_axis_angle_quat(rng.normal(size=3), np.radians(turn_deg)), q0)
    return pos.astype(np.float32), quat.astype(np.float32)


def camera_forward(quats_xyzw: np.ndarray) -> np.ndarray:
    """Viewing direction (the camera's local +x) of each quaternion, (n, 3)."""
    q = np.asarray(quats_xyzw, np.float64)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=1)


def _body_group(name: str) -> str:
    """Which color group a rigid body of the xArm6 + Allegro (+ touch pads) asset belongs to."""
    if name.endswith("_fsr"):
        return "touch_pad"
    if name.endswith("_tip"):
        return "fingertip"
    if name in ("world", "link_base") or (name.startswith("link") and name[4:].isdigit()):
        return "arm"
    return "hand"  # base_link, palm, palm_center, link_<k>.0


def apply_fixed_colors(task: Any, colors: Dict[str, Sequence[float]]) -> Dict[str, int]:
    """Give every env the same realistic colors (decision 0010), replacing Isaac Gym's random link
    colors. `colors` maps group -> RGB in [0, 1] for groups arm, hand, fingertip, touch_pad, object.
    Returns the number of bodies per group (from env 0)."""
    gym = task.gym
    names = gym.get_actor_rigid_body_names(task.envs[0], task.arm_hands[0])
    groups = [_body_group(n) for n in names]
    vec = {g: gymapi.Vec3(*map(float, c)) for g, c in colors.items()}
    for env, hand, obj in zip(task.envs, task.arm_hands, task.objects):
        for k, g in enumerate(groups):
            gym.set_rigid_body_color(env, hand, k, gymapi.MESH_VISUAL_AND_COLLISION, vec[g])
        for k in range(gym.get_actor_rigid_body_count(env, obj)):
            gym.set_rigid_body_color(env, obj, k, gymapi.MESH_VISUAL_AND_COLLISION, vec["object"])
    counts: Dict[str, int] = {}
    for g in groups:
        counts[g] = counts.get(g, 0) + 1
    counts["object"] = gym.get_actor_rigid_body_count(task.envs[0], task.objects[0])
    return counts
