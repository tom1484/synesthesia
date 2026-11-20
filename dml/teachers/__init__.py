"""Frozen vision foundation models whose features supervise the RGB encoder.

These need Hugging Face `transformers` and run only in the feature-extraction
environment (`python-feat`, Python 3.11), through the `extract` stage. Nothing
in the simulator image imports them.
"""
from __future__ import annotations

from typing import Any


def load_teacher(kind: str, model_id: str, device: Any) -> Any:
    """Build a teacher by kind ("dinov2", "clip", "depth-anything-v2")."""
    if kind == "dinov2":
        from dml.teachers.dinov2 import DINOv2
        return DINOv2(model_id, device)
    if kind == "clip":
        from dml.teachers.clip import CLIP
        return CLIP(model_id, device)
    if kind == "depth-anything-v2":
        from dml.teachers.depth_anything import DepthAnythingV2
        return DepthAnythingV2(model_id, device)
    raise ValueError(f"unknown teacher kind {kind!r}")
