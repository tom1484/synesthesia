"""Losses for imitating the depth policy (Paper Plan 2.6).

- act: upstream's BC loss (distill_bc_warmup.py): squared error between the student's action mean and
  the target action clamped to [-1, 1], summed over action dimensions, averaged over the batch.
- 3D summary: the fused vector against the depth policy's 256-number summary, after normalizing the
  summary per channel with training-set statistics. Theia's recipe on normalized targets:
  0.9 * (1 - cosine similarity) + 0.1 * smooth L1. Weighted by `weight` against the action loss.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

COS_WEIGHT, L1_WEIGHT = 0.9, 0.1


def bc_loss(mu: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (mu - torch.clamp(target, -1.0, 1.0)).pow(2).sum(dim=-1).mean()


def summary_loss(fused: torch.Tensor, summary_normalized: torch.Tensor) -> Dict[str, torch.Tensor]:
    cos = (1.0 - F.cosine_similarity(fused, summary_normalized, dim=-1)).mean()
    l1 = F.smooth_l1_loss(fused, summary_normalized)
    return {"cos": cos, "l1": l1, "main": COS_WEIGHT * cos + L1_WEIGHT * l1}


def policy_loss(out: Dict[str, torch.Tensor], action: torch.Tensor, summary_normalized: Optional[torch.Tensor],
                weight: float) -> Dict[str, torch.Tensor]:
    """Total loss for target `act` (weight 0 or no summary) or `act-3d`."""
    terms = {"bc": bc_loss(out["mu"], action)}
    total = terms["bc"]
    if summary_normalized is not None:
        s = summary_loss(out["fused"], summary_normalized)
        terms.update({"summary_cos": s["cos"], "summary_l1": s["l1"]})
        if weight > 0:
            total = total + weight * s["main"]
    terms["total"] = total
    return terms
