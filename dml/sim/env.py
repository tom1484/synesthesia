"""Build the upstream rotation task outside of upstream's training scripts."""
from __future__ import annotations

from typing import Any, List

import isaacgym  # noqa: F401  (before torch)
import isaacgymenvs  # registers the OmegaConf resolvers that upstream configs use
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from dml.paths import REPO_ROOT

UPSTREAM_CFG = REPO_ROOT / "isaacgymenvs" / "cfg"


def compose_upstream(overrides: List[str]) -> DictConfig:
    """isaacgymenvs/cfg/config.yaml with Hydra overrides, as `isaacgymenvs/train.py` would see it.

    Upstream's `hydra.main` gives no version_base, i.e. Hydra 1.1 semantics, which its
    `hydra/job_logging: disabled` default (no `override` keyword) depends on.
    """
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(UPSTREAM_CFG), version_base="1.1"):
        return compose(config_name="config", overrides=list(overrides))


def make_task(cfg: DictConfig) -> Any:
    """Instantiate the task class named by the composed config (a VecTask)."""
    from isaacgymenvs.tasks import isaacgym_task_map
    from isaacgymenvs.utils.reformat import omegaconf_to_dict
    from isaacgymenvs.utils.utils import set_np_formatting, set_seed

    set_np_formatting()
    set_seed(cfg.seed, torch_deterministic=cfg.torch_deterministic)
    return isaacgym_task_map[cfg.task.name](
        cfg=omegaconf_to_dict(cfg.task),
        rl_device=cfg.rl_device,
        sim_device=cfg.sim_device,
        graphics_device_id=cfg.graphics_device_id,
        headless=cfg.headless,
        virtual_screen_capture=False,
        force_render=False,
    )


__all__ = ["compose_upstream", "make_task", "isaacgymenvs"]
