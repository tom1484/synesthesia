"""Depth Anything V2 teacher (Large): the depth head's last hidden features, as Theia uses Depth
Anything ("head features", 32 channels), pooled to the same 16 x 16 grid as DINOv2's tokens.

The model sees the same 224 x 224 image as the student and the other teachers, with only its own
mean/std (no resize to 518, no crop), so its 16 x 16 patch grid lines up with DINOv2's. The head
upsamples to the input size (224 x 224) before `conv2`; `activation1` (the ReLU after `conv2`) is the
last 32-channel map before the depth output. Each 14 x 14 pixel block, one backbone patch, is averaged
into one token: (16, 16, 32). Theia kept that map at 64 x 64; our translators map 16 x 16 grids only
(dml/encoders/translators.py), so the map is pooled to the patch grid instead.

There is no [CLS] token; `cls` is the mean over the 16 x 16 tokens.
Weights: depth-anything/Depth-Anything-V2-Large-hf (CC-BY-NC-4.0: research use).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

from dml.teachers.base import ViTTeacher


class DepthAnythingV2(ViTTeacher):
    kind = "depth-anything-v2"
    patch = 14

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Large-hf", device: Any = "cuda"):
        processor = AutoImageProcessor.from_pretrained(model_id)
        super().__init__(DepthAnythingForDepthEstimation.from_pretrained(model_id), processor.image_mean,
                         processor.image_std, model_id, device)
        self._features: Dict[str, torch.Tensor] = {}
        self.model.head.activation1.register_forward_hook(
            lambda module, inputs, output: self._features.__setitem__("head", output))

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """uint8 images (B, H, W, 3) -> tokens (B, H/14, W/14, C) and cls (B, C), float32; C = 32 (Large)."""
        x = self.preprocess(images)
        if x.shape[-1] % self.patch or x.shape[-2] % self.patch:
            raise ValueError(f"image size {tuple(x.shape[-2:])} is not a multiple of {self.patch}")
        self.model(pixel_values=x)
        head = self._features.pop("head").float()  # (B, 32, H, W)
        tokens = F.avg_pool2d(head, kernel_size=self.patch)  # (B, 32, H/14, W/14)
        tokens = tokens.permute(0, 2, 3, 1).contiguous()
        return tokens, tokens.mean(dim=(1, 2))

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d["output"] = ("depth head activation1 (ReLU after conv2), 32 channels at input resolution, "
                       "averaged over each 14x14 patch -> tokens (H/14, W/14, 32); cls = token mean")
        return d
