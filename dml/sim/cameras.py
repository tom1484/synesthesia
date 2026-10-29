"""RGB camera rigs added to an already-built task, without patching upstream.

Upstream creates its own depth camera after `prepare_sim`, so sensors can be added
at that point; these are independent of upstream's observation pipeline. The task
must keep its graphics device: with `legacy_obs=True` and headless, that needs the
top-level task key `enableCameraSensors: True` (override `+task.enableCameraSensors=True`).
Poses are in each environment's local frame, set with look-at (up is +z).
"""
from __future__ import annotations

from typing import Any, Sequence, Tuple

import numpy as np
from isaacgym import gymapi, gymtorch

import torch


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

    def place(self, positions: np.ndarray, targets: np.ndarray) -> None:
        for env, handle, p, t in zip(self.task.envs, self.handles, positions, targets):
            self.gym.set_camera_location(handle, env, gymapi.Vec3(*map(float, p)), gymapi.Vec3(*map(float, t)))

    def capture(self) -> torch.Tensor:
        """Render every camera; returns uint8 (num_envs, H, W, 3) on the sim device."""
        # Same sequence as upstream's VecTask.fetch_camera_observations.
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)
        rgb = torch.stack([image[..., :3] for image in self.images])  # copies before access ends
        self.gym.end_access_image_tensors(self.sim)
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
