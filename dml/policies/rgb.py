"""The RGB-and-touch policy (Paper Plan 2.4). Plain PyTorch: trains and tests without Isaac Gym.

    image (224 x 224 uint8) --ViT--> patch tokens (14 x 14 x C)
        --compress--> 256 numbers                                  (image feature)
    [image feature, normalized student obs] --fusion--> 256 numbers (fused vector, compared with the
                                                                     depth policy's 3D summary)
    [fused vector, normalized student obs] --512-256-256 MLP--> action mean

The student observation is upstream's 340-number vector (4 stacked frames of joint positions, the 16
touch sensors, the rotation axis and the previous joint targets), the same input the depth policy's
action network gets next to its 3D summary. It is normalized with fixed statistics from the training
data, as the depth policy normalizes it with running statistics.

Compression keeps where things are in the image: each patch token is projected to `token_dim` numbers,
and the flattened grid goes through a linear layer to 256 (as a spatial "flatten" head, rather than
pooling that would discard position). The action network mirrors the depth policy's: ELU MLP
512 -> 256 -> 256, then a linear layer to the action mean.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from dml.encoders.vit import ViT

SUMMARY_DIM = 256


def mlp(sizes, activation=nn.ELU, last_activation: bool = True) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_activation:
            layers.append(activation())
    return nn.Sequential(*layers)


class RGBPolicy(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, arch: str = "vit_tiny", image_size: int = 224,
                 patch_size: int = 16, token_dim: int = 16, fusion_hidden: int = 512,
                 action_units=(512, 256, 256)):
        super().__init__()
        self.encoder = ViT(arch, image_size=image_size, patch_size=patch_size)
        c, h, w = self.encoder.feature_size
        self.token_proj = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, token_dim), nn.GELU())
        self.compress = nn.Linear(h * w * token_dim, SUMMARY_DIM)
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

    def image_feature(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(images)[:, 1:]  # drop [CLS]: (B, H*W, C)
        return self.compress(self.token_proj(tokens).flatten(1))

    def forward(self, images: torch.Tensor, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """images: uint8 (B, H, W, 3); obs: (B, obs_dim) raw student observation.
        Returns the action mean ("mu") and the fused vector ("fused")."""
        o = self.normalize(obs)
        fused = self.fusion(torch.cat([self.image_feature(images), o], dim=-1))
        mu = self.mu(self.actor(torch.cat([fused, o], dim=-1)))
        return {"mu": mu, "fused": fused}

    def freeze_encoder(self) -> None:
        """Experiment 3: the encoder is fixed; compression, fusion and the action network still train."""
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and not any(p.requires_grad for p in self.encoder.parameters()):
            self.encoder.eval()  # a frozen encoder stays in eval mode
        return self


def load_encoder_weights(policy: RGBPolicy, state: Dict[str, torch.Tensor]) -> Optional[str]:
    """Copy a pretrained encoder (the `encoder.*` entries of a train_encoder checkpoint's model)."""
    enc = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    if not enc:
        raise KeyError("no encoder.* weights in the checkpoint")
    missing, unexpected = policy.encoder.load_state_dict(enc, strict=True), None
    return None if missing is None else str(missing)
