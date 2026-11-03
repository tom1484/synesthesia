"""Roll out a policy for one episode per environment and record each episode.

Only each environment's first episode counts. Stopping at the first N finished episodes
across many environments, as rl_games' player does, would over-count the short ones.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List

import isaacgym  # noqa: F401  (before torch)
import torch
from isaacgym.torch_utils import quat_rotate, quat_rotate_inverse

from dml.evaluation import END_CAUSES, axis_rotation


def end_causes(task: Any) -> Dict[str, torch.Tensor]:
    """Which of the axis task's end conditions hold now, per env.

    Mirrors compute_hand_reward_finger for single-object sets other than the cross ones
    (object set C): after task.step(), they explain every env that reset_buf marks done.
    """
    if task.object_set_id in ("ball", "non-convex", "cross", "cross3", "cross5", "cross_t", "cross_y",
                              "cross_bmr"):
        raise NotImplementedError(f"end conditions for object set {task.object_set_id!r}")
    # angle between the spin axis and where the object's initial spin axis points now
    start_axis = quat_rotate_inverse(task.object_init_quat, task.spin_axis)
    tilt = torch.arccos((task.spin_axis * quat_rotate(task.object_rot, start_axis)).sum(-1))
    return {
        "fall": torch.norm(task.object_pos - task.goal_pos, p=2, dim=-1) >= task.fall_dist,
        "tilt": tilt > 0.4 * 3.1415926,
        "drift": task.object_pos[:, 0] - 0.59 < 0,
        "timeout": task.progress_buf >= task.max_episode_length - 1,
    }


def run_episodes(task: Any, act: Callable[[torch.Tensor], torch.Tensor],
                 log: Callable[[str], None] = print) -> List[Dict[str, Any]]:
    """Step every env until its first episode ends; one record per env.

    `reward` sums the task reward over the episode, the terminal step's fall penalty
    included, as rl_games' training reward does. `rotation_rad` sums each step's rotation
    about the spin axis, from the orientation the task saved before the step
    (`last_object_rot`, after any reset) to the one after it.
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
        obs_dict, rew, done, _ = task.step(act(obs))
        obs = obs_dict["obs"]
        rotation += torch.where(active, axis_rotation(task.last_object_rot, task.object_rot, task.spin_axis), 0.0)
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
