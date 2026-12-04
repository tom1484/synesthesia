"""The blind student (policy.input=none): the RGB policy without its image. L4 of
knowledge/plans/Analysis of Unexpected Results.md: can the task be copied from touch and proprioception alone?

The same layers as dml.policies.rgb.RGBPolicy minus the encoder and compression: the image feature is a
constant zero, so `fusion` sees only the normalized student observation, and the action network gets
[fused vector, observation] as before. Parameter names match RGBPolicy's (fusion.*, actor.*, mu.*).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from dml.policies.rgb import SUMMARY_DIM, mlp


class BlindPolicy(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, fusion_hidden: int = 512, action_units=(512, 256, 256)):
        super().__init__()
        self.fusion = nn.Sequential(nn.Linear(SUMMARY_DIM + obs_dim, fusion_hidden), nn.GELU(),
                                    nn.Linear(fusion_hidden, SUMMARY_DIM))
        self.actor = mlp([SUMMARY_DIM + obs_dim, *action_units])
        self.mu = nn.Linear(action_units[-1], num_actions)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.obs_dim, self.num_actions = obs_dim, num_actions

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-5) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(torch.clamp(std, min=eps))

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / self.obs_std, -5.0, 5.0)

    def forward(self, images: torch.Tensor, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """images: ignored (may be empty); obs: (B, obs_dim). Returns "mu" and "fused"."""
        o = self.normalize(obs)
        fused = self.fusion(torch.cat([o.new_zeros(o.shape[0], SUMMARY_DIM), o], dim=-1))
        mu = self.mu(self.actor(torch.cat([fused, o], dim=-1)))
        return {"mu": mu, "fused": fused}

    @classmethod
    def from_checkpoint(cls, state: dict) -> "BlindPolicy":
        p = state["policy"]
        model = cls(state["obs_dim"], state["num_actions"], fusion_hidden=p["fusion_hidden"],
                    action_units=tuple(p["action_units"]))
        model.load_state_dict(state["model"])
        return model

    def freeze_encoder(self) -> None:
        raise ValueError("the blind student has no encoder to freeze")
