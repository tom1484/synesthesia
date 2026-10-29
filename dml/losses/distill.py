"""Theia's feature-distillation loss.

Port of `RobotVisionFM.get_loss` and the `cos_l1` main loss of `train_rvfm.py`
(github.com/rai-opensource/theia). Per teacher, on normalized targets:

- cos: 1 - cosine similarity of the whole flattened feature map, batch mean;
- l1:  smooth L1 (beta 1) over all elements;
- mse: over all elements (logged only).

Teachers are averaged with equal weight, and main = 0.9 cos + 0.1 l1.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

COS_WEIGHT, L1_WEIGHT = 0.9, 0.1


def distill_loss(pred: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Returns main/cos/l1/mse averaged over teachers, plus `<metric>/<teacher>` entries."""
    out: Dict[str, torch.Tensor] = {}
    n = len(pred)
    totals = {"cos": 0.0, "l1": 0.0, "mse": 0.0}
    for name, p in pred.items():
        p, t = p.float(), target[name].float()
        terms = {
            "cos": (1.0 - F.cosine_similarity(p.flatten(1), t.flatten(1), dim=1)).mean(),
            "l1": F.smooth_l1_loss(p, t),
            "mse": F.mse_loss(p, t),
        }
        for k, v in terms.items():
            out[f"{k}/{name}"] = v.detach()
            totals[k] = totals[k] + v / n
    out.update(totals)
    out["main"] = COS_WEIGHT * totals["cos"] + L1_WEIGHT * totals["l1"]
    return out
