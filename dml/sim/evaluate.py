"""Roll out a policy for one episode per environment and record each episode.

Only each environment's first episode counts. Stopping at the first N finished episodes
across many environments, as rl_games' player does, would over-count the short ones.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import isaacgym  # noqa: F401  (before torch)
import numpy as np
import torch
from isaacgym.torch_utils import quat_rotate, quat_rotate_inverse

from dml.evaluation import END_CAUSES, axis_rotation


def tilt_angle(task: Any) -> torch.Tensor:
    """Angle (rad) between the spin axis and where the object's initial spin axis points now."""
    start_axis = quat_rotate_inverse(task.object_init_quat, task.spin_axis)
    return torch.arccos((task.spin_axis * quat_rotate(task.object_rot, start_axis)).sum(-1))


def observed_quat_start(task: Any) -> int:
    """Index of the object's xyzw quaternion in the policy's observation.

    The teacher's observation (full_stack_pointcloud) is n_stack frames of proprioception and
    touch, then the object's position, quaternion, velocities and point-cloud embedding.
    """
    if task.obs_type != "full_stack_pointcloud" or task.ablation_mode in ("no-tactile", "multi-modality"):
        raise NotImplementedError(f"observation layout of {task.obs_type!r}, {task.ablation_mode!r}")
    return task.n_stack * task.n_obs_dim + 3


def end_causes(task: Any) -> Dict[str, torch.Tensor]:
    """Which of the axis task's end conditions hold now, per env.

    Mirrors compute_hand_reward_finger for single-object sets other than the cross ones
    (object set C): after task.step(), they explain every env that reset_buf marks done.
    """
    if task.object_set_id in ("ball", "non-convex", "cross", "cross3", "cross5", "cross_t", "cross_y",
                              "cross_bmr"):
        raise NotImplementedError(f"end conditions for object set {task.object_set_id!r}")
    return {
        "fall": torch.norm(task.object_pos - task.goal_pos, p=2, dim=-1) >= task.fall_dist,
        "tilt": tilt_angle(task) > 0.4 * 3.1415926,
        "drift": task.object_pos[:, 0] - 0.59 < 0,
        "timeout": task.progress_buf >= task.max_episode_length - 1,
    }


class Trace:
    """Every env's state at each step of its first episode, to see how episodes end.

    Arrays are [step, env, ...], recorded after each step; entries after an env's episode
    ended are zero. `obs_quat` is the object quaternion the policy saw when it chose that
    step's action, `action` the policy's hand actions before the task adds noise, `target`
    and `dof_pos` the hand's joint targets and positions (rad; limits in `hand_lower`,
    `hand_upper`), `contacts` how many of the 16 touch sensors read at least 1 N.
    """

    def __init__(self, quat_start: int):
        self.quat_start = quat_start
        self.steps: Dict[str, List[torch.Tensor]] = {}

    def record(self, task: Any, obs: torch.Tensor, actions: torch.Tensor, reward: torch.Tensor,
               rotation: torch.Tensor, active: torch.Tensor) -> None:
        hand = slice(6, 22)
        now = {"obs_quat": obs[:, self.quat_start:self.quat_start + 4], "quat": task.object_rot,
               "pos": task.object_pos, "angvel": task.object_angvel, "tilt": tilt_angle(task),
               "rotation": rotation, "reward": reward, "action": actions[:, hand],
               "target": task.prev_targets[:, hand], "dof_pos": task.arm_hand_dof_pos[:, hand],
               "contacts": task.finger_contacts.sum(-1)}
        for k, v in now.items():
            v = v.detach().to(active.device).float()
            mask = active.reshape(-1, *[1] * (v.dim() - 1))
            self.steps.setdefault(k, []).append(torch.where(mask, v, torch.zeros_like(v)).cpu())

    def save(self, path: Path, task: Any, episodes: List[Dict[str, Any]]) -> None:
        arrays = {k: torch.stack(v).numpy() for k, v in self.steps.items()}
        arrays["hand_lower"] = task.arm_hand_dof_lower_limits[6:22].detach().cpu().numpy()
        arrays["hand_upper"] = task.arm_hand_dof_upper_limits[6:22].detach().cpu().numpy()
        arrays["episode_steps"] = np.array([e["steps"] for e in episodes])
        np.savez_compressed(path, **arrays)


def run_episodes(task: Any, act: Callable[[torch.Tensor], torch.Tensor],
                 log: Callable[[str], None] = print,
                 see: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
                 trace: Optional[Trace] = None,
                 watch: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None) -> List[Dict[str, Any]]:
    """Step every env until its first episode ends; one record per env.

    `reward` sums the task reward over the episode, the terminal step's fall penalty
    included, as rl_games' training reward does. `rotation_rad` sums each step's rotation
    about the spin axis, from the orientation the task saved before the step
    (`last_object_rot`, after any reset) to the one after it. `see(obs, turns)`, if given,
    changes each observation before the policy gets it, knowing each env's rotation so far in
    turns; `trace` records every step; `watch(turns, active)`, if given, is called right after the
    policy acts, with each env's turns before that step and whether its first episode is still on
    (dml.video.FrameRecorder reads the image the policy just saw).
    """
    n, device = task.num_envs, task.device
    step_seconds = task.dt * task.control_freq_inv
    active = torch.ones(n, dtype=torch.bool, device=device)
    reward = torch.zeros(n, device=device)
    rotation = torch.zeros(n, device=device)
    steps = torch.zeros(n, dtype=torch.long, device=device)
    causes = {c: torch.zeros(n, dtype=torch.bool, device=device) for c in END_CAUSES}

    obs = task.reset()["obs"]
    for t in range(task.max_episode_length):  # the timeout ends every episode by then
        seen = see(obs, rotation / (2 * math.pi)) if see else obs
        actions = act(seen)
        if watch is not None:
            watch(rotation / (2 * math.pi), active)
        obs_dict, rew, done, _ = task.step(actions)
        obs = obs_dict["obs"]
        step_rotation = axis_rotation(task.last_object_rot, task.object_rot, task.spin_axis)
        if trace is not None:
            trace.record(task, seen, actions, rew, step_rotation, active)
        rotation += torch.where(active, step_rotation, 0.0)
        reward += torch.where(active, rew.to(device), 0.0)
        steps += active.long()
        ended = active & done.to(device).bool()
        if ended.any():
            for c, now in end_causes(task).items():
                causes[c] |= ended & now
        active &= ~ended
        if t % 100 == 0 or not active.any():
            log(f"step {t + 1}: {n - int(active.sum())} of {n} episodes ended")
        if not active.any():
            break
    if active.any():
        raise RuntimeError(f"{int(active.sum())} episodes still running after {task.max_episode_length} steps")

    names = [str(o) for o in task.used_training_objects]
    object_ids = task.object_class_indices.reshape(n, -1)[:, 0].tolist()
    cause_lists = [[c for c in END_CAUSES if causes[c][i]] for i in range(n)]
    return [{"env": i, "object_id": int(object_ids[i]), "object": names[object_ids[i]],
             "reward": float(reward[i]), "steps": int(steps[i]), "seconds": float(steps[i]) * step_seconds,
             "rotation_rad": float(rotation[i]), "rotation_turns": float(rotation[i]) / (2 * math.pi),
             "causes": cause_lists[i]}
            for i in range(n)]
