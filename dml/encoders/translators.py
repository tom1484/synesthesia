"""Theia's feature translators: one small training-only head per teacher.

Port of `LightConvAdapterHead` / `LightConvFeatureTranslator` ("lconv", Theia's
default) from github.com/rai-opensource/theia, `src/theia/models/adapter_heads.py`.
A head maps the student's spatial tokens (C_s, H_s, W_s) to one teacher's
(C_t, H_t, W_t): a 3x3 transposed conv pads 14x14 to 16x16 when needed, then two
3x3 convs with LayerNorms over the whole map, then a per-token linear to C_t.
Only the encoder is kept after pretraining; the heads are discarded.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

Size = Tuple[int, int, int]  # (C, H, W)


class LightConvHead(nn.Module):
    def __init__(self, source: Size, target: Size, hidden_size_factor: float = 1.0):
        super().__init__()
        cs, hs, ws = source
        ct, ht, wt = target
        if hs != ws or ht != wt:
            raise NotImplementedError(f"square feature maps only, got {source} -> {target}")
        hidden = int(cs * hidden_size_factor)
        self.source = source
        if hs == ht:
            self.pad: nn.Module = nn.Identity()
        elif hs == 14 and ht == 16:
            self.pad = nn.ConvTranspose2d(cs, cs, kernel_size=3, stride=1)  # 14 -> 16
        else:
            raise NotImplementedError(f"spatial size {hs} -> {ht} is not supported (Theia handles 14->16 and n->n)")
        self.adapter = nn.Sequential(
            nn.LayerNorm([cs, ht, ht]),
            nn.Conv2d(cs, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.LayerNorm([hidden, ht, ht]),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.LayerNorm([hidden, ht, ht]),
        )
        self.out = nn.Linear(hidden, ct)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Spatial tokens (B, H_s*W_s, C_s) -> (B, H_t*W_t, C_t)."""
        b, n, c = tokens.shape
        h = self.source[1]
        x = tokens.transpose(1, 2).reshape(b, c, h, h)
        x = self.adapter(self.pad(x))
        return self.out(x.flatten(2).transpose(1, 2))


class Translators(nn.Module):
    """One head per teacher. Input: encoder tokens with [CLS] first; [CLS] is dropped."""

    def __init__(self, source: Size, targets: Dict[str, Size], hidden_size_factor: float = 1.0):
        super().__init__()
        self.names = list(targets)
        # ModuleDict keys cannot contain dots; teacher names may.
        self.heads = nn.ModuleDict({self.key(t): LightConvHead(source, tuple(s), hidden_size_factor)
                                    for t, s in targets.items()})

    @staticmethod
    def key(name: str) -> str:
        return name.replace(".", "_")

    def forward(self, tokens: torch.Tensor, names: Sequence[str] = ()) -> Dict[str, torch.Tensor]:
        spatial = tokens[:, 1:]
        return {t: self.heads[self.key(t)](spatial) for t in (names or self.names)}
