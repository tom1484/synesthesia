"""Shared teacher behavior: preprocessing and splitting a ViT's output into tokens."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import torch


class ViTTeacher:
    """A frozen ViT-style model whose last hidden state is [CLS] followed by patch tokens.

    Every teacher sees the same 224 x 224 image as the student, with only its own
    mean/std normalization: no resize and no center crop. Theia instead ran each
    model's Hugging Face processor (DINOv2's crops the center 224 of a 256 resize,
    CLIP's does not), which leaves the teachers' token grids misaligned.
    """

    kind = ""

    def __init__(self, model: torch.nn.Module, mean: Sequence[float], std: Sequence[float],
                 model_id: str, device: Any):
        self.model = model.to(device).eval()
        self.model_id = model_id
        self.device = torch.device(device)
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 (B, H, W, 3) -> normalized float (B, 3, H, W) on the model's device."""
        x = images.to(self.device).permute(0, 3, 1, 2).float() / 255.0
        return (x - self.mean) / self.std

    def hidden_state(self, pixel_values: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """uint8 images (B, H, W, 3) -> tokens (B, h, w, C) and cls (B, C), float32."""
        hidden = self.hidden_state(self.preprocess(images)).float()
        cls, patches = hidden[:, 0], hidden[:, 1:]
        side = math.isqrt(patches.shape[1])
        if side * side != patches.shape[1]:
            raise ValueError(f"{patches.shape[1]} patch tokens do not form a square grid")
        return patches.reshape(len(patches), side, side, -1), cls

    def revision(self) -> Any:
        """Hub commit of the loaded weights. Some configs (CLIPVisionConfig) drop
        `_commit_hash`, so fall back to the snapshot directory in the local cache."""
        commit = getattr(self.model.config, "_commit_hash", None)
        if commit:
            return commit
        try:
            from huggingface_hub import try_to_load_from_cache
            path = try_to_load_from_cache(self.model_id, "config.json")
            return Path(path).parent.name if isinstance(path, str) else None
        except ImportError:
            return None

    def describe(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "model_id": self.model_id,
            "revision": self.revision(),
            "input": "224x224 uint8 RGB, no resize or crop",
            "mean": self.mean.flatten().tolist(),
            "std": self.std.flatten().tolist(),
            "output": "last_hidden_state; [CLS] -> cls, patch tokens -> tokens (H, W, C)",
        }
