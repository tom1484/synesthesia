"""DINOv2 teacher, as in Theia (`Dinov2Model.last_hidden_state`, after the final LayerNorm)."""
from __future__ import annotations

from typing import Any

import torch
from transformers import AutoImageProcessor, Dinov2Model

from dml.teachers.base import ViTTeacher


class DINOv2(ViTTeacher):
    kind = "dinov2"

    def __init__(self, model_id: str = "facebook/dinov2-large", device: Any = "cuda"):
        processor = AutoImageProcessor.from_pretrained(model_id)
        super().__init__(Dinov2Model.from_pretrained(model_id), processor.image_mean, processor.image_std,
                         model_id, device)

    def hidden_state(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Dinov2 interpolates its position embeddings to the input size: 224 / 14 = 16x16 tokens.
        return self.model(pixel_values=pixel_values).last_hidden_state
