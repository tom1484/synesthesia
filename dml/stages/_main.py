"""Shared entry point for stages.

    python -m dml.stages.<stage> [exp=<ID>] [key=value ...]

Composes dml/cfg/config.yaml with the command-line overrides (Hydra's compose API,
so no Hydra output directories or logging setup), finds this run's directories,
and writes the run artifacts: config.yaml, inputs.json and metrics.json.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

from dml.data.shards import write_json_atomic
from dml.paths import RunDirs, run_dirs

CFG_DIR = Path(__file__).resolve().parent.parent / "cfg"


def load_config(overrides: List[str]) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CFG_DIR), version_base=None):
        return compose(config_name="config", overrides=list(overrides))


class Run:
    def __init__(self, stage: str, cfg: DictConfig, dirs: RunDirs):
        self.stage, self.cfg, self.dirs = stage, cfg, dirs
        self.start = time.time()

    def log(self, message: str) -> None:
        print(f"[{self.stage} {time.time() - self.start:7.1f}s] {message}", flush=True)

    def artifact(self, name: str) -> Path:
        path = self.dirs.artifacts_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_inputs(self, inputs: Dict[str, Any]) -> None:
        """Names (and manifest digests) of every dataset and model this run consumed."""
        write_json_atomic(self.artifact("inputs.json"), inputs)

    def write_metrics(self, metrics: Dict[str, Any], variant: str = "", split: str = "") -> None:
        record = {"exp": self.cfg.exp_id, "variant": variant, "seed": self.cfg.seed, "stage": self.stage,
                  "split": split, "run_id": self.dirs.run_id, **metrics}
        write_json_atomic(self.artifact("metrics.json"), record)


def main(stage: str, body: Callable[[Run], None], argv: Optional[List[str]] = None) -> Run:
    cfg = load_config(sys.argv[1:] if argv is None else argv)
    dirs = run_dirs(f"{cfg.exp_id}-{stage}")
    dirs.ckpt_dir.mkdir(parents=True, exist_ok=True)
    run = Run(stage, cfg, dirs)
    run.artifact("config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    run.log(f"run {dirs.run_id}: checkpoints in {dirs.ckpt_dir}, artifacts in {dirs.artifacts_dir}")
    body(run)
    run.log("done")
    return run
