"""Run a trained rl_games policy (the privileged teacher) to drive the task.

Builds the network from the composed upstream config and loads a checkpoint the
way upstream's `distill_collect.py` does.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import isaacgym  # noqa: F401  (before torch)
import torch
from omegaconf import DictConfig
from rl_games.algos_torch import model_builder, torch_ext

from isaacgymenvs.utils.reformat import omegaconf_to_dict


def driver_inputs(driver: DictConfig) -> Dict[str, str]:
    """The policy's entry in a run's inputs.json."""
    source = {"run": driver.run} if driver.get("run") else {"pretrained": driver.name}
    return {**source, "checkpoint": driver.checkpoint}


class PolicyDriver:
    def __init__(self, cfg: DictConfig, task: Any, checkpoint: Path, stochastic: bool = True):
        params = omegaconf_to_dict(cfg.train.params)
        network = model_builder.ModelBuilder().load(params)
        self.model = network.build({
            "actions_num": task.num_actions,
            "input_shape": (task.num_obs,),
            "num_seqs": task.num_envs,
            "value_size": 1,
            "normalize_value": params["config"]["normalize_value"],
            "normalize_input": params["config"]["normalize_input"],
        }).to(task.rl_device)
        state = torch_ext.load_checkpoint(str(checkpoint))
        self.model.load_state_dict(state["model"])
        if params["config"]["normalize_input"] and "running_mean_std" in state:
            self.model.running_mean_std.load_state_dict(state["running_mean_std"])
        self.model.eval()
        self.stochastic = stochastic

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        """Sampled (or mean) actions, clamped to [-1, 1] as rl_games does before stepping.

        `obs` is the task's observation: a tensor (legacy_obs=True) or, with the point-cloud inputs on
        (dml/cfg/task/axis_x_pc.yaml), a dict whose "obs" entry is the teacher's vector, as upstream's
        distill_collect.py reads it."""
        if isinstance(obs, dict):
            obs = obs["obs"]
        res = self.model({"is_train": False, "prev_actions": None, "obs": obs, "rnn_states": None})
        return torch.clamp(res["actions"] if self.stochastic else res["mus"], -1.0, 1.0)

    @torch.no_grad()
    def forward(self, obs) -> Dict[str, torch.Tensor]:
        """One pass for recording: the actions to step with (as `act`), and the unclamped mean and sigma
        (labels for behavior cloning, as upstream's distill_collect.py stores the expert's)."""
        if isinstance(obs, dict):
            obs = obs["obs"]
        res = self.model({"is_train": False, "prev_actions": None, "obs": obs, "rnn_states": None})
        actions = res["actions"] if self.stochastic else res["mus"]
        return {"actions": torch.clamp(actions, -1.0, 1.0), "mus": res["mus"], "sigmas": res["sigmas"]}


class PointCloudDriver:
    """Run the matched-budget depth control (a train_policy checkpoint with policy.input=pointcloud) in the
    task: it reads the task's 808-point cloud (task=axis_x_pc) and student observation, like the depth policy."""

    def __init__(self, task: Any, checkpoint: Path):
        from dml.policies.pointcloud import PointCloudPolicy
        state = torch.load(str(checkpoint), map_location="cpu")
        assert state["policy"].get("input") == "pointcloud", "not a point-cloud control checkpoint"
        self.model = PointCloudPolicy.from_checkpoint(state).to(task.rl_device).eval()
        self.last_fused = None

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        out = self.model(obs["pointcloud"], obs["student_obs"])
        self.last_fused = out["fused"]
        return torch.clamp(out["mu"], -1.0, 1.0)


class BlindDriver:
    """Run the blind student (a train_policy checkpoint with policy.input=none): it reads only the student
    observation (task.env.is_distillation=True), no camera."""

    def __init__(self, task: Any, checkpoint: Path):
        from dml.policies.blind import BlindPolicy
        state = torch.load(str(checkpoint), map_location="cpu")
        assert state["policy"].get("input") == "none", "not a blind-student checkpoint"
        self.model = BlindPolicy.from_checkpoint(state).to(task.rl_device).eval()
        self.last_fused = None

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        out = self.model(None, obs["student_obs"])
        self.last_fused = out["fused"]
        return torch.clamp(out["mu"], -1.0, 1.0)


class RGBDriver:
    """Run an RGB-and-touch policy (a dml.stages.train_policy checkpoint) in the task: each step renders
    the policy camera (`rig`, placed and colored by the caller) and reads the student observation, which
    the task provides when task.env.is_distillation=True."""

    def __init__(self, task: Any, rig: Any, checkpoint: Path):
        from types import SimpleNamespace
        from dml.policies.rgb import RGBPolicy
        state = torch.load(str(checkpoint), map_location="cpu")
        p = SimpleNamespace(**state["policy"])
        self.model = RGBPolicy(state["obs_dim"], state["num_actions"], arch=p.arch, image_size=p.image_size,
                               patch_size=p.patch_size, token_dim=p.token_dim, fusion_hidden=p.fusion_hidden,
                               action_units=tuple(p.action_units))
        self.model.load_state_dict(state["model"])
        self.model.to(task.rl_device).eval()
        self.rig = rig
        self.last_fused = None
        self.last_rgb = None  # the image the policy last saw, perception noise included (demo videos)

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        rgb = self.rig.capture()
        self.last_rgb = rgb
        out = self.model(rgb, obs["student_obs"])
        self.last_fused = out["fused"]
        return torch.clamp(out["mu"], -1.0, 1.0)
