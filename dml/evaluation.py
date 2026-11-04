"""Episode metrics for evaluating a policy in the simulator, as Robot Synesthesia reports them.

The paper (arXiv 2312.01853, Table I) runs 500 episodes of 50 s per policy and reports
- CRR, cumulative rotation reward: "the reward our agent obtains in an episode", i.e. the
  task reward summed over the episode;
- TTF, time to fall: the episode's length in seconds, 50 s when nothing ends it early.

We add why each episode ended and the net rotation about the task axis (the paper's real-robot
metric CRA, in turns). CPU only; the rollout that produces the episodes is dml/sim/evaluate.py.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

# The axis task's end conditions (compute_hand_reward_finger), in the order they are reported.
END_CAUSES = ("fall", "tilt", "drift", "timeout")


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of xyzw quaternions (Isaac Gym's layout)."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz], dim=-1)


def quat_about(axis: torch.Tensor, angle: float) -> torch.Tensor:
    """xyzw quaternion of a right-handed rotation by `angle` (rad) about the unit `axis`."""
    return torch.cat([axis * math.sin(angle / 2), axis.new_tensor([math.cos(angle / 2)])])


def rotate_observed_quat(obs: torch.Tensor, start: int, q: torch.Tensor) -> torch.Tensor:
    """A copy of `obs` with the xyzw quaternion at obs[:, start:start + 4] rotated by `q` in the
    world frame (q * obs quaternion); everything else is unchanged.

    With q = quat_about(spin axis, a), the policy sees the object as if it had started a further
    `a` round the spin axis, while the simulated object is unchanged.
    """
    out = obs.clone()
    out[:, start:start + 4] = quat_mul(q.expand(len(obs), 4), obs[:, start:start + 4])
    return out


def wrap_observed_quat(obs: torch.Tensor, start: int, turns: torch.Tensor) -> torch.Tensor:
    """A copy of `obs` in which every env that has turned at least half a turn (`turns`) sees its
    object quaternion at obs[:, start:start + 4] with the sign that makes w <= 0.

    q and -q are the same orientation, so only how it is written changes. Starting from identity,
    the policy then sees every later orientation as it looked between half a turn and 1.5 turns
    on, and never again as it looked at the start.
    """
    q = obs[:, start:start + 4]
    flip = (turns >= 0.5) & (q[:, 3] > 0)
    out = obs.clone()
    out[:, start:start + 4] = torch.where(flip[:, None], -q, q)
    return out


def axis_rotation(q_prev: torch.Tensor, q_cur: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Signed angle (rad) of the rotation from q_prev to q_cur, projected on the unit `axis`.

    Quaternions are xyzw in the world frame; positive is right-handed about `axis`, the
    direction the task's spin reward pays for.
    """
    conj = q_prev * q_prev.new_tensor([-1.0, -1.0, -1.0, 1.0])
    rel = quat_mul(q_cur, conj)
    rel = torch.where(rel[..., 3:] < 0, -rel, rel)  # the shorter way round
    v, w = rel[..., :3], rel[..., 3]
    n = v.norm(dim=-1)
    # rotation vector = v * angle / |v|, with angle = 2 atan2(|v|, w); 2 / w as |v| -> 0
    scale = torch.where(n > 1e-8, 2 * torch.atan2(n, w) / n.clamp_min(1e-8), 2 / w)
    return ((v * scale[..., None]) * axis).sum(-1)


def _stats(x: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std())}


def summarize(episodes: List[Dict[str, Any]], max_seconds: float) -> Dict[str, Any]:
    """metrics.json numbers from per-episode records (see dml/sim/evaluate.py).

    Means and standard deviations are over episodes. `ended_by` counts every end condition
    that held at an episode's last step, so its fractions can sum to more than 1.
    """
    n = len(episodes)
    crr = [e["reward"] for e in episodes]
    ttf = [e["seconds"] for e in episodes]
    turns = [e["rotation_rad"] / (2 * math.pi) for e in episodes]
    out: Dict[str, Any] = {
        "episodes": n,
        "max_seconds": max_seconds,
        "crr": _stats(crr),
        "ttf_s": _stats(ttf),
        "rotation_turns": _stats(turns),
        "reward_per_step": float(np.sum(crr) / np.sum([e["steps"] for e in episodes])),
        "ended_by": {c: sum(c in e["causes"] for e in episodes) / n for c in END_CAUSES},
        "ended_by_several": sum(len(e["causes"]) > 1 for e in episodes) / n,
        "ended_unexplained": sum(not e["causes"] for e in episodes),
    }
    per_object: Dict[str, Any] = {}
    for name in sorted({e["object"] for e in episodes}):
        mine = [e for e in episodes if e["object"] == name]
        per_object[name] = {"episodes": len(mine),
                            "crr_mean": float(np.mean([e["reward"] for e in mine])),
                            "ttf_s_mean": float(np.mean([e["seconds"] for e in mine])),
                            "full_length": sum("timeout" in e["causes"] for e in mine) / len(mine)}
    out["per_object"] = per_object
    return out
