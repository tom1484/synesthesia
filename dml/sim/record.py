"""Record pretraining images: a policy drives the task while one camera per
environment renders from a fresh random viewpoint every frame."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List

import isaacgym  # noqa: F401  (before torch)
import numpy as np
import torch

from dml.data.shards import ShardWriter
from dml.sim.cameras import RgbRig, camera_forward, policy_camera_poses, sample_viewpoints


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
    # The first `policy_fraction` of the envs keep the policy camera's pose (the depth camera's) on
    # every frame; the rest get a fresh random viewpoint each frame (Experiment Plan step 6).
    n_policy = int(round(n * float(view.get("policy_fraction", 0.0))))
    random_ids = list(range(n_policy, n))
    pol_pos, pol_quat = policy_camera_poses(n_policy)
    pol_target = pol_pos + camera_forward(pol_quat).astype(np.float32)
    if n_policy:
        rig.set_transforms(pol_pos, pol_quat, env_ids=range(n_policy))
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
        pos, target = sample_viewpoints(len(random_ids), rng, view.target, view.target_jitter, tuple(view.radius),
                                        tuple(view.azimuth), tuple(view.elevation))
        if random_ids:
            rig.place(pos, target, env_ids=random_ids)
        pos, target = np.concatenate([pol_pos, pos]), np.concatenate([pol_target, target])
        rgb = rig.capture()
        writer.add(rgb=rgb.cpu().numpy(), env_id=env_id, episode=episode.cpu().numpy(),
                   frame=np.full(n, frame, np.int32), cam_pos=pos, cam_target=target,
                   cam_fov=np.full(n, rig.fov, np.float32), **task_state(task))
        # (policy-pose envs record their look-at point one metre along the viewing direction)
        if frame % 10 == 0 or frame == frames - 1:
            rate = sim_steps * n / max(time.time() - t0, 1e-6)
            log(f"frame {frame + 1}/{frames}: {(frame + 1) * n} images, {rate:.0f} env-steps/s, "
                f"{int(episode.sum())} episodes ended")
    return {"images": frames * n, "sim_steps": sim_steps, "seconds": time.time() - t0,
            "episodes_ended": int(episode.sum()), "mean_resets_per_step": float(np.mean(resets)) if resets else 0.0}


def record_paired(task: Any, depth: Any, rig: RgbRig, writer: ShardWriter, cam_pos: np.ndarray,
                  cam_quat: np.ndarray, frames: int, every: int, warmup: int, store_pointcloud: bool,
                  log: Callable[[str], None] = print, expert: Any = None) -> Dict[str, Any]:
    """The depth policy (`depth`, dml.sim.depth_policy.DepthPolicy) drives the task with the point-cloud
    inputs on (task axis_x_pc). Every `every` steps after `warmup`, every env's policy-camera image is
    recorded with the student observation, the depth policy's action mean and sigma, and its 3D summary,
    all for the same moment: the observation the policy acts on, and the scene rendered before stepping.
    The depth policy steps with its sampled actions, as upstream's collection samples the expert's.

    With `expert` (dml.sim.driver.PolicyDriver, e.g. expert-v2), the expert drives instead, with its own
    sampled actions as `expert-demos` was recorded, and `action`/`action_sigma` are the expert's; the
    depth policy still gives `summary`, and its action mean on the same frame goes to `depth_action`."""
    driver = depth if expert is None else expert
    n = task.num_envs
    episode = torch.zeros(n, dtype=torch.int32, device=task.device)
    env_id = np.arange(n, dtype=np.int32)
    fov = np.full(n, rig.fov, np.float32)
    obs = task.reset()["obs"]
    sim_steps, t0, written = 0, time.time(), 0
    for frame in range(frames):
        for k in range(warmup if frame == 0 else every):
            if k == (warmup if frame == 0 else every) - 1:
                break  # the last step of the round happens after recording
            obs_dict, _, done, _ = task.step(driver.act(obs))
            obs = obs_dict["obs"]
            episode += done.to(episode.device).int()
            sim_steps += 1
        out = depth.forward(obs)
        lead = out if expert is None else expert.forward(obs)
        rgb = rig.capture()
        row = dict(rgb=rgb.cpu().numpy(), student_obs=obs["student_obs"].cpu().numpy(),
                   action=lead["mus"].cpu().numpy(), action_sigma=lead["sigmas"].cpu().numpy(),
                   summary=out["summary"].float().cpu().numpy(), env_id=env_id,
                   episode=episode.cpu().numpy(), cam_pos=cam_pos, cam_quat=cam_quat, cam_fov=fov)
        if expert is not None:
            row["depth_action"] = out["mus"].cpu().numpy()
        state = task_state(task)
        for key in ("object_id", "object_pos", "object_quat", "fingertip_pos", "tactile", "step"):
            row[key] = state[key]
        if store_pointcloud:
            row["pointcloud"] = obs["pointcloud"].half().cpu().numpy()
        writer.add(**row)
        written += n
        obs_dict, _, done, _ = task.step(lead["actions"])
        obs = obs_dict["obs"]
        episode += done.to(episode.device).int()
        sim_steps += 1
        if frame % 10 == 0 or frame == frames - 1:
            rate = sim_steps * n / max(time.time() - t0, 1e-6)
            log(f"frame {frame + 1}/{frames}: {written} samples, {rate:.0f} env-steps/s, "
                f"{int(episode.sum())} episodes ended")
    return {"samples": written, "sim_steps": sim_steps, "seconds": time.time() - t0,
            "episodes_ended": int(episode.sum())}
