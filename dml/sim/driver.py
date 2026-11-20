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
