"""Training curves: TensorBoard always, Weights & Biases when a key is available.

    with Tracker(run, ckpt_dir / "tb") as track:
        track.scalars({"train/main": loss}, step)

TensorBoard event files go to the given directory, inside the checkpoint directory,
so infra uploads them with the run. The `wandb` config group controls W&B:

- `auto` logs online when an API key is available (`WANDB_API_KEY`, or a netrc
  entry, which infra `gpu init` installs from `wandb.key_file`). Without a key, W&B
  stays off. `WANDB_MODE` in the environment takes precedence.
- `online` requires a key.
- `offline` writes a local run, to upload later with `wandb sync`.
- `disabled` turns W&B off.

The W&B run id is the run id, so a resumed run continues its own curves. W&B never
stops training: if it fails to start, the run logs why and keeps TensorBoard.
"""
from __future__ import annotations

import json
import netrc
import os
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from dml.data.shards import write_json_atomic
from dml.stages._main import Run

MODES = ("auto", "online", "offline", "disabled")


def have_api_key() -> bool:
    """Whether wandb would find a key: `WANDB_API_KEY`, or a netrc entry for the W&B host."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    host = urlparse(os.environ.get("WANDB_BASE_URL") or "https://api.wandb.ai").hostname
    path = os.path.expanduser(os.environ.get("NETRC") or "~/.netrc")
    try:
        return netrc.netrc(path).authenticators(host) is not None
    except (OSError, netrc.NetrcParseError):
        return False


def resolve_mode(mode: str) -> str:
    """The W&B mode to run with: `online`, `offline` or `disabled`."""
    if mode not in MODES:
        raise ValueError(f"wandb.mode must be one of {MODES}, got {mode!r}")
    if mode == "auto":
        env = os.environ.get("WANDB_MODE")
        if env:
            return {"run": "online", "dryrun": "offline"}.get(env, env)
        return "online" if have_api_key() else "disabled"
    if mode == "online" and not have_api_key():
        raise RuntimeError("wandb.mode=online, but there is no W&B API key. Set WANDB_API_KEY, or "
                           "save one where wandb.key_file says (`gpu config`; default ~/.config/mlinfra/wandb-key) "
                           "and run `gpu init <alias>`")
    return mode


def infra_metadata(run: Run) -> Dict[str, Any]:
    """What infra `train` recorded about this run (image, GPU, source commit), if anything."""
    path = run.dirs.out_dir / "metadata" / "run.json"
    if not path.exists():
        return {}
    meta = json.loads(path.read_text())
    source = meta.get("source") or {}
    return {"instance": meta.get("instance_alias"), "image_version": meta.get("image_version"),
            "gpu": meta.get("gpu"), "git_commit": source.get("git_commit"), "git_dirty": source.get("git_dirty")}


class Tracker:
    def __init__(self, run: Run, tb_dir: Path):
        w = run.cfg.wandb
        mode = resolve_mode(w.mode)
        self.run = run
        self.tb = SummaryWriter(str(tb_dir))
        self.wandb = None
        self.wandb_start = 0
        if mode == "disabled":
            run.log("W&B off" + (" (no API key)" if w.mode == "auto" else "") + "; TensorBoard only")
            return
        config = OmegaConf.to_container(run.cfg, resolve=True)
        config["infra"] = infra_metadata(run)
        run.dirs.out_dir.mkdir(parents=True, exist_ok=True)  # else wandb falls back to a temp dir
        try:
            import wandb
            self.wandb = wandb.init(
                project=w.project, entity=w.entity, id=run.dirs.run_id, name=run.dirs.run_id,
                resume="allow", group=run.cfg.exp_id, job_type=run.stage, tags=list(w.tags),
                config=config, dir=str(run.dirs.out_dir), mode=mode)
        except Exception as e:  # noqa: BLE001  (curves must not cost the run)
            run.log(f"W&B failed to start ({type(e).__name__}: {e}); TensorBoard only")
            return
        # A resumed W&B run drops steps below its last one; skip them instead of warning.
        self.wandb_start = self.wandb.step
        info = {"mode": mode, "entity": self.wandb.entity, "project": self.wandb.project,
                "id": self.wandb.id, "url": self.wandb.url}
        write_json_atomic(run.artifact("wandb.json"), info)
        run.log(f"W&B {mode}: {self.wandb.url or self.wandb.dir}")

    def scalars(self, metrics: Dict[str, float], step: int) -> None:
        for k, v in metrics.items():
            self.tb.add_scalar(k, v, step)
        if self.wandb is not None and step >= self.wandb_start:
            self.wandb.log(metrics, step=step)

    def summary(self, metrics: Dict[str, Any]) -> None:
        if self.wandb is not None:
            self.wandb.summary.update(metrics)

    def close(self, exit_code: int = 0) -> None:
        self.tb.close()
        if self.wandb is not None:
            wandb_run, self.wandb = self.wandb, None
            try:
                wandb_run.finish(exit_code=exit_code)
            except Exception as e:  # noqa: BLE001  (curves must not cost the run)
                self.run.log(f"W&B failed to finish ({type(e).__name__}: {e})")

    def __enter__(self) -> "Tracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> Optional[bool]:
        self.close(0 if exc_type is None else 1)
        return None
