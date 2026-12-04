"""Run the depth-and-touch policy (upstream's BC student, multi-modality-plus) and read its 3D summary.

The network is rl_games' A2C builder with a PointNet (6 -> 64 -> 256, max over points): the 256-number
`pc_encoder` output is concatenated to the normalized student observation and goes through the
512 -> 256 -> 256 MLP (isaacgymenvs/cfg/train/AllegroArmMOARPPO.yaml). Upstream's BC trainer
(distill_bc_warmup.py) replaces two "padding" point values with the cloud's first point before every
forward pass; this does the same, so the policy sees inputs like those it was trained on.

The checkpoint is what distill_bc_warmup.py saves (`model_bc_<it>.pth`): its "model" entry holds the
student's weights and its input normalization.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import isaacgym  # noqa: F401  (before torch)
import torch
from omegaconf import DictConfig
from rl_games.algos_torch import model_builder, torch_ext

from isaacgymenvs.utils.reformat import omegaconf_to_dict

# distill_bc_warmup.py update(): points whose xyz equal these are padding.
PADDING_XYZ = ((-5.7225e-01, -1.0681e-04, -1.7850e-01), (-5.3432e-01, 1.5243e-06, -2.0256e-01))


def fill_padding(pointcloud: torch.Tensor) -> torch.Tensor:
    """Replace padding points by each cloud's first point, as upstream's BC trainer does (vectorized).
    pointcloud: (B, N, 6)."""
    out = pointcloud.clone()
    xyz = out[..., :3]
    pad = torch.zeros(out.shape[:2], dtype=torch.bool, device=out.device)
    for value in PADDING_XYZ:
        # upstream: torch.where(pc[:, :3] == value) selects a point if ANY coordinate matches
        pad |= (xyz == torch.tensor(value, device=out.device, dtype=out.dtype)).any(dim=-1)
    if pad.any():
        first = out[:, :1].expand_as(out)
        out[pad] = first[pad]
    return out


class DepthPolicy:
    def __init__(self, cfg: DictConfig, task: Any, checkpoint: Path, stochastic: bool = True,
                 action_sigma: Optional[Sequence[float]] = None,
                 summary_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None):
        params = omegaconf_to_dict(cfg.train.params)
        network = model_builder.ModelBuilder().load(params)
        obs_dim = task.num_student_obs
        state = torch_ext.load_checkpoint(str(checkpoint))
        # upstream's no-pc ablation (distill.ablation_mode=no-pc; analysis G4): the same MLP on the student
        # observation alone, without the PointNet
        self.no_pc = not any(".pc_encoder." in k for k in state["model"])
        self.model = network.build({
            "actions_num": task.num_actions,
            "input_shape": (obs_dim,) if self.no_pc else {"obs": (obs_dim,), "pointcloud": (808, 6)},
            "num_seqs": task.num_envs,
            "value_size": 1,
            "normalize_value": params["config"]["normalize_value"],
            "normalize_input": params["config"]["normalize_input"],
        }).to(task.rl_device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.stochastic = stochastic
        # BC never trains the policy's log-std (it stays 0: sigma 1.0 on every action), so sampling with
        # it is close to random. action_sigma replaces it with fixed per-action standard deviations
        # (dml/cfg/depth/depth_policy_v1.yaml: expert-v2's learned ones; knowledge/decisions/0017).
        self.action_sigma = None if action_sigma is None else torch.tensor(
            list(action_sigma), dtype=torch.float32, device=task.rl_device)
        if self.action_sigma is not None:
            assert self.action_sigma.shape == (task.num_actions,), self.action_sigma.shape
        self._summary: Dict[str, torch.Tensor] = {}
        # summary_fn(student_obs, summary) -> the summary the actor gets instead (analysis G2: the
        # intervention); "summary" in forward()'s output stays the PointNet's own.
        self.summary_fn, self._obs = summary_fn, None
        if self.no_pc and summary_fn is not None:
            raise ValueError("a no-pc policy has no summary to replace")
        if not self.no_pc:
            self.model.a2c_network.pc_encoder.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._summary["pc"] = output[0]
        if self.summary_fn is None:
            return None
        replaced = self.summary_fn(self._obs, output[0]).to(output[0].dtype)
        return (replaced,) + tuple(output[1:])

    @torch.no_grad()
    def forward(self, obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """obs: the task's observation dict (student_obs, pointcloud). Returns actions (sampled or
        mean, clamped to [-1, 1]), mus, sigmas and the 256-number 3D summary."""
        if self.no_pc:
            x = obs["student_obs"]
        else:
            x = {"obs": obs["student_obs"], "pointcloud": fill_padding(obs["pointcloud"])}
        self._obs = obs["student_obs"]
        res = self.model({"is_train": False, "prev_actions": None, "obs": x, "rnn_states": None})
        sigmas = res["sigmas"] if self.action_sigma is None else self.action_sigma.expand_as(res["mus"])
        if not self.stochastic:
            actions = res["mus"]
        elif self.action_sigma is None:
            actions = res["actions"]
        else:
            actions = res["mus"] + sigmas * torch.randn_like(res["mus"])
        return {"actions": torch.clamp(actions, -1.0, 1.0), "mus": res["mus"], "sigmas": sigmas,
                "summary": self._summary.pop("pc", None)}

    def act(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward(obs)["actions"]
