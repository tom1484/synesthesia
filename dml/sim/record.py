"""Record pretraining images: a policy drives the task while one camera per
environment renders from a fresh random viewpoint every frame."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List

import isaacgym  # noqa: F401  (before torch)
import numpy as np
import torch

from dml.data.shards import ShardWriter
from dml.sim.cameras import RgbRig, sample_viewpoints


def task_state(task: Any) -> Dict[str, np.ndarray]:
    """Per-environment state recorded with each frame.

    Reads what the task's compute_observations() refreshed at the end of the last step.
    The task's position tensors are already in each environment's local frame, the
    frame camera poses use (checked on an instance: every env reports its object near
    (0.63, 0.01, 0.22) although env origins are 1.5 m apart).
    """
    return {
        # Not object_class_indices_tensor: upstream re-zeroes it after creating the envs.
        "object_id": task.object_class_indices.cpu().numpy().astype(np.int16),
        "object_pos": task.object_pos.cpu().numpy(),
        "object_quat": task.object_rot.cpu().numpy(),
        "fingertip_pos": task.fingertip_pos.cpu().numpy(),
        "dof_pos": task.arm_hand_dof_pos.cpu().numpy(),
        "tactile": (task.sensed_contacts > 0.5).to(torch.uint8).cpu().numpy(),
        "step": task.progress_buf.cpu().numpy().astype(np.int32),
    }


def record_images(task: Any, act: Callable[[torch.Tensor], torch.Tensor], rig: RgbRig, writer: ShardWriter,
                  view: Any, frames: int, every: int, warmup: int, seed: int,
                  log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Step `task` with `act`; every `every` steps (after `warmup`), render all envs once.

    `view` holds the viewpoint distribution (see dml/cfg/cameras/). Returns run statistics.
    """
    rng = np.random.default_rng(seed)
    n = task.num_envs
    episode = torch.zeros(n, dtype=torch.int32, device=task.device)
    env_id = np.arange(n, dtype=np.int32)
    obs = task.reset()["obs"]
    sim_steps, t0 = 0, time.time()
    resets: List[int] = []
    for frame in range(frames):
        for _ in range(warmup if frame == 0 else every):
            obs_dict, _, done, _ = task.step(act(obs))
            obs = obs_dict["obs"]
            episode += done.to(episode.device).int()
            resets.append(int(done.sum()))
            sim_steps += 1
        pos, target = sample_viewpoints(n, rng, view.target, view.target_jitter, tuple(view.radius),
                                        tuple(view.azimuth), tuple(view.elevation))
        rig.place(pos, target)
        rgb = rig.capture()
        writer.add(rgb=rgb.cpu().numpy(), env_id=env_id, episode=episode.cpu().numpy(),
                   frame=np.full(n, frame, np.int32), cam_pos=pos, cam_target=target,
                   cam_fov=np.full(n, rig.fov, np.float32), **task_state(task))
        if frame % 10 == 0 or frame == frames - 1:
            rate = sim_steps * n / max(time.time() - t0, 1e-6)
            log(f"frame {frame + 1}/{frames}: {(frame + 1) * n} images, {rate:.0f} env-steps/s, "
                f"{int(episode.sum())} episodes ended")
    return {"images": frames * n, "sim_steps": sim_steps, "seconds": time.time() - t0,
            "episodes_ended": int(episode.sum()), "mean_resets_per_step": float(np.mean(resets)) if resets else 0.0}
