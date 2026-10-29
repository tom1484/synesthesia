"""Plain ViT image encoder (DeiT sizes), written out to avoid a timm/transformers
dependency in the Python 3.8 simulator image.

It has the architecture and initialization of the student Theia distills into:
Hugging Face `ViTModel` built from the `facebook/deit-*-patch16-224` configs with
random weights, i.e. a [CLS] token, learned position embeddings, pre-norm blocks
with biased qkv, and a final LayerNorm (eps 1e-6 as in DeiT, not Hugging Face's
1e-12). Images go in as uint8 RGB; ImageNet normalization happens inside.
"""
from __future__ import annotations

from typing import Dict, NamedTuple, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ViTSize(NamedTuple):
    dim: int
    depth: int
    heads: int


ARCHS: Dict[str, ViTSize] = {
    "vit_tiny": ViTSize(192, 12, 3),    # DeiT-Tiny: 5.5 M parameters without a head
    "vit_small": ViTSize(384, 12, 6),   # DeiT-Small: 21.7 M
}


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ViT(nn.Module):
    def __init__(self, arch: str = "vit_tiny", image_size: int = 224, patch_size: int = 16):
        super().__init__()
        size = ARCHS[arch]
        if image_size % patch_size:
            raise ValueError("image_size must be a multiple of patch_size")
        self.arch, self.dim, self.patch_size = arch, size.dim, patch_size
        self.grid = image_size // patch_size
        self.patch_embed = nn.Conv2d(3, size.dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, size.dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid * self.grid, size.dim))
        self.blocks = nn.ModuleList([Block(size.dim, size.heads) for _ in range(size.depth)])
        self.norm = nn.LayerNorm(size.dim, eps=1e-6)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Hugging Face ViT initialization (initializer_range 0.02), as in Theia's from-scratch student.
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    @property
    def feature_size(self) -> Tuple[int, int, int]:
        """(C, H, W) of the spatial tokens."""
        return self.dim, self.grid, self.grid

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 (B, H, W, 3) or (B, 3, H, W) -> normalized float (B, 3, H, W)."""
        if images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)
        x = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        return (x - self.mean) / self.std

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Tokens after the final LayerNorm: (B, 1 + H*W, C), [CLS] first."""
        x = self.patch_embed(self.preprocess(images)).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
