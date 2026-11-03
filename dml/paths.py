"""Where datasets, frozen models and run outputs live.

The only module that knows the instance layout (`/workspace/...`) and the
`MLINFRA_*` variables that infra `train` exports. On an instance a run gets its
directories from `train`; anywhere else (a local debug run) everything goes under
the git-ignored, never-synced `./runs/`.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def workspace() -> Path:
    """Root holding datasets/ and pretrained/: `$DML_WORKSPACE`, else /workspace, else ./runs/workspace."""
    if os.environ.get("DML_WORKSPACE"):
        return Path(os.environ["DML_WORKSPACE"])
    if Path("/workspace/datasets").is_dir():
        return Path("/workspace")
    return REPO_ROOT / "runs" / "workspace"


def check_name(name: str) -> str:
    """Dataset and model names are flat, because infra `data pull NAME` moves a whole name."""
    if not NAME_RE.match(name):
        raise ValueError(f"invalid name {name!r}: use only [A-Za-z0-9._-]")
    return name


def dataset_dir(name: str) -> Path:
    return workspace() / "datasets" / check_name(name)


def pretrained_dir(name: str) -> Path:
    return workspace() / "pretrained" / check_name(name)


def run_checkpoints_dir(run_id: str) -> Path:
    """Checkpoints of a run, where it wrote them or where infra `ckpt pull RUN` puts them."""
    return workspace() / "checkpoints" / check_name(run_id)


def policy_checkpoint(policy) -> Path:
    """A policy config's checkpoint (dml/cfg/driver/): a promoted model under
    pretrained/<name>/ or, when it names a training `run`, a file in that run's checkpoints."""
    if policy.get("run"):
        return run_checkpoints_dir(policy.run) / policy.checkpoint
    return pretrained_dir(policy.name) / policy.checkpoint


@dataclass(frozen=True)
class RunDirs:
    run_id: str
    ckpt_dir: Path   # checkpoints; infra uploads it to experiments/<RUN_ID>/checkpoints/
    out_dir: Path    # holds logs/ and metadata/ (infra) and artifacts/ (ours)

    @property
    def artifacts_dir(self) -> Path:
        return self.out_dir / "artifacts"

    @property
    def is_local(self) -> bool:
        return self.run_id.startswith("local-")


def run_dirs(name: str = "debug") -> RunDirs:
    """This run's directories, from infra `train` or, without it, a local fallback."""
    run_id = os.environ.get("MLINFRA_RUN_ID")
    if run_id:
        return RunDirs(run_id, Path(os.environ["MLINFRA_CKPT_DIR"]), Path(os.environ["MLINFRA_OUT_DIR"]))
    run_id = "local-%s-%s" % (time.strftime("%Y%m%d-%H%M%S"), check_name(name))
    root = REPO_ROOT / "runs" / run_id
    return RunDirs(run_id, root / "checkpoints", root / "outputs")
