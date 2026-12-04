"""The depth policy's 3D summary predicted from the student observation alone (analysis plan G2).

An MLP from the normalized 340-number student observation to the normalized 256-number summary, fitted by
dml.stages.fit_summary on depth-driven frames. Running the depth policy with its summary replaced by this
prediction (evaluate.summary=predicted) keeps exactly what proprioception and touch already tell about
the point cloud's summary and removes the rest: if the policy still turns the object, the point cloud
gave it nothing beyond the observation.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn


class SummaryPredictor(nn.Module):
    def __init__(self, obs_dim: int = 340, summary_dim: int = 256, hidden: Sequence[int] = (1024, 1024)):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, summary_dim))
        for name, dim in (("obs_mean", obs_dim), ("obs_std", obs_dim), ("sum_mean", summary_dim), ("sum_std", summary_dim)):
            self.register_buffer(name, torch.zeros(dim) if "mean" in name else torch.ones(dim))
        self.hidden = list(hidden)

    def forward_normalized(self, obs: torch.Tensor) -> torch.Tensor:
        """Raw observation -> normalized summary (the space the fit's loss is in)."""
        return self.net(torch.clamp((obs - self.obs_mean) / self.obs_std, -5.0, 5.0))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Raw observation (B, obs_dim) -> summary on the depth policy's own scale (B, summary_dim)."""
        return self.forward_normalized(obs.float()) * self.sum_std + self.sum_mean

    def state(self) -> dict:
        return {"model": self.state_dict(), "obs_dim": self.obs_mean.numel(), "summary_dim": self.sum_mean.numel(),
                "hidden": self.hidden}

    @classmethod
    def from_state(cls, state: dict) -> "SummaryPredictor":
        m = cls(state["obs_dim"], state["summary_dim"], state["hidden"])
        m.load_state_dict(state["model"])
        return m


MODES = ("clean", "predicted", "shuffled", "mean")


def summary_fn(mode: str, predictor: Optional[SummaryPredictor] = None
               ) -> Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """The depth policy's summary replacement for evaluate.summary=`mode`: None (clean) or f(obs, summary).
    predicted: `predictor`(obs); mean: the predictor's training-mean summary; shuffled: the summaries of
    the same step reassigned to random other envs (real summaries of other states, often other shapes)."""
    if mode not in MODES:
        raise ValueError(f"evaluate.summary must be one of {MODES}, got {mode!r}")
    if mode == "clean":
        return None
    if mode == "shuffled":
        return lambda obs, s: s[torch.randperm(s.shape[0], device=s.device)]
    if predictor is None:
        raise ValueError(f"evaluate.summary={mode} needs evaluate.summary_predictor (a fit_summary run)")
    if mode == "mean":
        return lambda obs, s: predictor.sum_mean.expand_as(s)
    return lambda obs, s: predictor(obs)
