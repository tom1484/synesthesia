"""Shared fixtures: a throwaway workspace and synthetic recordings and feature caches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dml.data.shards import ShardWriter, manifest_digest
from dml.data.splits import object_split, split_rule, write_splits

OBJECTS = ["obj_a", "obj_b", "obj_c", "obj_d"]


@pytest.fixture
def workspace(tmp_path, monkeypatch) -> Path:
    """DML_WORKSPACE and the MLINFRA_* run variables all point into tmp_path; W&B is off."""
    monkeypatch.setenv("DML_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("WANDB_MODE", "disabled")  # a local W&B login must not make tests log online
    monkeypatch.setenv("MLINFRA_RUN_ID", "20000101-000000-test")
    monkeypatch.setenv("MLINFRA_CKPT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("MLINFRA_OUT_DIR", str(tmp_path / "out"))
    return tmp_path / "ws"


def make_recording(root: Path, n_env: int = 4, frames: int = 6, size: int = 32, shard_size: int = 7,
                   heldout=("obj_d",)) -> Path:
    """An `images` dataset with env e holding object e % 4, one episode change midway, and splits."""
    rng = np.random.default_rng(0)
    writer = ShardWriter(root, "images", shard_size=shard_size)
    for frame in range(frames):
        writer.add(
            rgb=rng.integers(0, 256, size=(n_env, size, size, 3), dtype=np.uint8),
            env_id=np.arange(n_env, dtype=np.int32),
            episode=np.full(n_env, frame // 3, np.int32),
            step=np.full(n_env, frame, np.int32),
            frame=np.full(n_env, frame, np.int32),
            object_id=(np.arange(n_env) % len(OBJECTS)).astype(np.int16),
            object_pos=rng.normal(size=(n_env, 3)).astype(np.float32),
            object_quat=rng.normal(size=(n_env, 4)).astype(np.float32),
            fingertip_pos=rng.normal(size=(n_env, 4, 3)).astype(np.float32),
            dof_pos=rng.normal(size=(n_env, 22)).astype(np.float32),
            tactile=rng.integers(0, 2, size=(n_env, 16), dtype=np.uint8),
            cam_pos=rng.normal(size=(n_env, 3)).astype(np.float32),
            cam_target=rng.normal(size=(n_env, 3)).astype(np.float32),
            cam_fov=np.full(n_env, 55.0, np.float32),
        )
    writer.close(meta={"objects": OBJECTS})
    from dml.data.shards import ShardReader
    images = ShardReader(root)
    splits = object_split(OBJECTS, images.read("object_id"), images.read("env_id"), images.read("episode"),
                          list(heldout), 0.25, 0)
    write_splits(root, splits, split_rule(list(heldout), 0.25, 0))
    return root


def make_cache(recording: Path, root: Path, grid=(16, 16), channels: int = 8) -> Path:
    """A `features` dataset aligned with `recording`, with stats.npz."""
    from dml.data.shards import ShardReader
    images = ShardReader(recording)
    rng = np.random.default_rng(1)
    writer = ShardWriter(root, "features", shard_size=images.manifest["shards"][0]["count"])
    writer.add(tokens=rng.normal(size=(images.count, *grid, channels)).astype(np.float16),
               cls=rng.normal(size=(images.count, channels)).astype(np.float16))
    np.savez(root / "stats.npz", mean=np.zeros(channels, np.float32), std=np.ones(channels, np.float32))
    writer.close(meta={"source": {"dataset": recording.name, "manifest_digest": manifest_digest(recording),
                                  "count": images.count}})
    return root


def make_paired(root: Path, n_env: int = 4, frames: int = 8, size: int = 32, obs_dim: int = 12,
                num_actions: int = 5, heldout=("obj_d",), pointcloud: bool = False,
                depth_action: bool = False) -> Path:
    """A `paired` dataset (point clouds and depth-policy labels only if asked) with env e holding object
    e % 4, and splits. With depth_action, depth_action = -action, so a test can tell the labels apart."""
    rng = np.random.default_rng(0)
    omit = ([] if pointcloud else ["pointcloud"]) + ([] if depth_action else ["depth_action"])
    writer = ShardWriter(root, "paired", shard_size=9, omit=tuple(omit))
    for frame in range(frames):
        extra = {"pointcloud": rng.normal(size=(n_env, 808, 6)).astype(np.float16)} if pointcloud else {}
        action = rng.uniform(-1, 1, size=(n_env, num_actions)).astype(np.float32)
        if depth_action:
            extra["depth_action"] = -action
        writer.add(**extra,
            rgb=rng.integers(0, 256, size=(n_env, size, size, 3), dtype=np.uint8),
            student_obs=rng.normal(size=(n_env, obs_dim)).astype(np.float32),
            action=action,
            action_sigma=np.full((n_env, num_actions), 0.1, np.float32),
            summary=rng.normal(size=(n_env, 256)).astype(np.float32),
            env_id=np.arange(n_env, dtype=np.int32),
            episode=np.full(n_env, frame // 4, np.int32),
            step=np.full(n_env, frame, np.int32),
            object_id=(np.arange(n_env) % len(OBJECTS)).astype(np.int16),
            object_pos=rng.normal(size=(n_env, 3)).astype(np.float32),
            object_quat=rng.normal(size=(n_env, 4)).astype(np.float32),
            fingertip_pos=rng.normal(size=(n_env, 4, 3)).astype(np.float32),
            tactile=rng.integers(0, 2, size=(n_env, 16), dtype=np.uint8),
            cam_pos=rng.normal(size=(n_env, 3)).astype(np.float32),
            cam_quat=rng.normal(size=(n_env, 4)).astype(np.float32),
            cam_fov=np.full(n_env, 69.4, np.float32),
        )
    writer.close(meta={"objects": OBJECTS})
    from dml.data.shards import ShardReader
    data = ShardReader(root)
    splits = object_split(OBJECTS, data.read("object_id"), data.read("env_id"), data.read("episode"),
                          list(heldout), 0.34, 0)
    write_splits(root, splits, split_rule(list(heldout), 0.34, 0))
    return root
