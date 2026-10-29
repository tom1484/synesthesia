"""Theia-style distillation student: one RGB encoder plus a translator head per teacher.

Mirrors `RobotVisionFM` (github.com/rai-opensource/theia, `src/theia/models/rvfm.py`)
with the "lconv" translator. Downstream stages keep only `encoder`.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

from dml.encoders.translators import Translators
from dml.encoders.vit import ViT


class DistillStudent(nn.Module):
    def __init__(self, targets: Dict[str, Tuple[int, int, int]], arch: str = "vit_tiny",
                 image_size: int = 224, patch_size: int = 16, hidden_size_factor: float = 1.0):
        super().__init__()
        self.encoder = ViT(arch, image_size=image_size, patch_size=patch_size)
        self.translators = Translators(self.encoder.feature_size, targets, hidden_size_factor)

    def forward(self, images: torch.Tensor, names: Sequence[str] = ()) -> Dict[str, torch.Tensor]:
        """uint8 images (B, H, W, 3) -> {teacher: predicted tokens (B, H_t*W_t, C_t)}."""
        return self.translators(self.encoder(images), names)
