"""CLIP image-encoder teacher, as in Theia (`CLIPVisionModel.last_hidden_state`,
the encoder output before the post-LayerNorm that only the pooled [CLS] gets)."""
from __future__ import annotations

from typing import Any

import torch
from transformers import AutoImageProcessor, CLIPVisionModel

from dml.teachers.base import ViTTeacher


class CLIP(ViTTeacher):
    kind = "clip"

    def __init__(self, model_id: str = "openai/clip-vit-large-patch14", device: Any = "cuda"):
        processor = AutoImageProcessor.from_pretrained(model_id)
        super().__init__(CLIPVisionModel.from_pretrained(model_id), processor.image_mean, processor.image_std,
                         model_id, device)

    def hidden_state(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # ViT-L/14 at its native 224: 16x16 patch tokens.
        return self.model(pixel_values=pixel_values).last_hidden_state
