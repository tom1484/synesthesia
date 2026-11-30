"""The matched-budget depth control (knowledge/decisions/0017): the depth policy's own network, trained with
the RGB policies' recipe (dml.stages.train_policy, policy.input=pointcloud) on paired-data's stored clouds.

Same layers as the depth policy (dml.sim.depth_policy, upstream's multi-modality-plus student): a PointNet
(6 -> 64 -> 256, GELU, max over points) whose 256-number output is concatenated with the normalized
student observation and goes through the 512 -> 256 -> 256 MLP to the action mean. Padding points
(any coordinate equal to the palm-centre offset's) are replaced by the cloud's first point first, as
upstream's BC trainer and the depth-policy driver do. The PointNet output is returned as "fused", so the
3D-summary loss and the probes apply as they do to an RGB policy.

`obs_clamp` (policy.obs_clamp): clamp the normalized observation to +-obs_clamp, as the RGB policy does
(+-5). 0, the original control, does not clamp; an input the training data never moved then reaches
the actor at its raw scale over the normalizer's floor (inspection S2, touch sensor 16).
"""
from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import nn

from dml.policies.rgb import SUMMARY_DIM, mlp

# distill_bc_warmup.py: points whose xyz match these (per coordinate) are padding
PADDING_XYZ = ((-5.7225e-01, -1.0681e-04, -1.7850e-01), (-5.3432e-01, 1.5243e-06, -2.0256e-01))


def fill_padding(cloud: torch.Tensor) -> torch.Tensor:
    """(B, N, 6): padding points replaced by each cloud's first point (a new tensor)."""
    xyz = cloud[..., :3]
    pad = torch.zeros(cloud.shape[:2], dtype=torch.bool, device=cloud.device)
    for value in PADDING_XYZ:
        pad |= (xyz == torch.tensor(value, device=cloud.device, dtype=cloud.dtype)).any(dim=-1)
    return torch.where(pad[..., None], cloud[:, :1].expand_as(cloud), cloud)


class PointCloudPolicy(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, action_units: Sequence[int] = (512, 256, 256),
                 point_channels: int = 6, obs_clamp: float = 0.0):
        super().__init__()
        self.obs_clamp = float(obs_clamp)
        self.local_mlp = nn.Sequential(nn.Linear(point_channels, 64), nn.GELU(), nn.Linear(64, SUMMARY_DIM))
        self.actor = mlp([SUMMARY_DIM + obs_dim, *action_units])
        self.mu = nn.Linear(action_units[-1], num_actions)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.obs_dim, self.num_actions = obs_dim, num_actions

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-5) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std.clamp(min=eps))

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self.obs_mean) / self.obs_std
        return torch.clamp(x, -self.obs_clamp, self.obs_clamp) if self.obs_clamp > 0 else x

    @classmethod
    def from_checkpoint(cls, state: dict) -> "PointCloudPolicy":
        """The model of a train_policy checkpoint (policy.input=pointcloud), weights loaded, on the CPU."""
        p = state["policy"]
        model = cls(state["obs_dim"], state["num_actions"], action_units=tuple(p["action_units"]),
                    obs_clamp=float(p.get("obs_clamp", 0.0) or 0.0))
        model.load_state_dict(state["model"])
        return model

    def forward(self, cloud: torch.Tensor, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """cloud (B, 808, 6), any float dtype; obs (B, obs_dim). Returns "mu" and "fused" (the PointNet
        output, the counterpart of the depth policy's 3D summary)."""
        feature = self.local_mlp(fill_padding(cloud.float())).max(dim=1).values
        mu = self.mu(self.actor(torch.cat([feature, self.normalize(obs)], dim=-1)))
        return {"mu": mu, "fused": feature}

    def freeze_encoder(self) -> None:
        raise ValueError("the point-cloud control has no pretrained encoder to freeze")
