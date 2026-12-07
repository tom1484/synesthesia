"""The policy camera's frames from an evaluation, for demo videos (`evaluate.video_envs`).

`FrameRecorder` keeps the image an RGB policy saw at each step of its first episode, perception noise
included, for the first `n` envs, with each env's turns about the task axis before that step (the count
that ends as episodes.jsonl's `rotation_turns`). `save` writes one file per env to
artifacts/eval/video/: `env<i>.npz` with `frames` (steps, H, W, 3) uint8 and `turns` (steps,) float32,
and `index.json` with each env's episode record (object, steps, rotation_turns, causes, and under
noise.kind=occlude the rectangle and the share of the object it hides). The policy acts at 10 Hz, so
frame k is at k / 10 s. dml.report.demo_video turns them into clips.

Pure numpy and torch: no Isaac Gym, so it is tested on the CPU (tests/test_video.py).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

STEP_SECONDS = 0.1  # the axis task's control step (dt 1/60 s x control_freq_inv 6)


class FrameRecorder:
    def __init__(self, n: int):
        if n < 1:
            raise ValueError("record at least one env")
        self.n = n
        self.frames: List[np.ndarray] = []  # per step: (n, H, W, 3) uint8
        self.turns: List[np.ndarray] = []   # per step: (n,)

    def record(self, rgb: Any, turns: Any) -> None:
        """One step: `rgb` (num_envs, H, W, 3) uint8, the image the policy just acted on; `turns`
        (num_envs,), each env's rotation before this step."""
        if rgb is None:
            raise RuntimeError("no policy image to record: evaluate.video_envs needs the rgb driver")
        self.frames.append(rgb[:self.n].detach().cpu().numpy())
        self.turns.append(turns[:self.n].detach().float().cpu().numpy())

    def save(self, out_dir: Path, episodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """One npz per env, cut at its episode's last step, and index.json; returns the index."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        index = []
        for i, ep in enumerate(episodes[:self.n]):
            steps = min(int(ep["steps"]), len(self.frames))
            frames = np.stack([f[i] for f in self.frames[:steps]])
            turns = np.array([t[i] for t in self.turns[:steps]], np.float32)
            name = f"env{i:03d}.npz"
            np.savez_compressed(out_dir / name, frames=frames, turns=turns)
            index.append({**ep, "file": name})
        with open(out_dir / "index.json", "w") as f:
            json.dump({"step_seconds": STEP_SECONDS, "envs": index}, f, indent=1)
        return index
