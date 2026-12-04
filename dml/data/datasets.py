"""Torch Datasets over recordings and their teacher feature caches."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dml.data.shards import ShardReader, manifest_digest
from dml.data.splits import load_splits

STATS = "stats.npz"


def load_stats(cache_root: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std of a feature cache's train-split tokens (float32, shape (C,))."""
    with np.load(Path(cache_root) / STATS) as f:
        return f["mean"].astype(np.float32), f["std"].astype(np.float32)


class DistillDataset(Dataset):
    """One split of a recording, paired with the teacher features computed from it.

    Items are {"rgb": uint8 (H, W, 3), <teacher>: float16 (H_t, W_t, C_t), ...}.
    Teacher features stay unnormalized here; the trainer normalizes them on the GPU.
    """

    def __init__(self, recording: Path, caches: Dict[str, Path], split: str):
        self.images = ShardReader(recording)
        self.caches = {name: ShardReader(path) for name, path in caches.items()}
        digest = manifest_digest(recording)
        for name, cache in self.caches.items():
            source = cache.meta.get("source", {})
            if cache.count != self.images.count or source.get("manifest_digest") != digest:
                raise ValueError(f"feature cache {name} was not computed from {recording}")
        self.indices = load_splits(recording)[split]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> Dict[str, torch.Tensor]:
        i = int(self.indices[k])
        item = {"rgb": torch.from_numpy(np.array(self.images.get("rgb", i)))}
        for name, cache in self.caches.items():
            item[name] = torch.from_numpy(np.array(cache.get("tokens", i)))
        return item


def episode_subset(data: ShardReader, indices: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """The indices of a random `fraction` of the (env_id, episode) trajectories among `indices` (sorted)."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    env = data.read("env_id").astype(np.int64)[indices]
    ep = data.read("episode").astype(np.int64)[indices]
    keys = env * (int(ep.max()) + 1) + ep
    unique = np.unique(keys)
    n = max(1, int(round(fraction * len(unique))))
    chosen = np.random.default_rng(seed).choice(unique, n, replace=False)
    return np.sort(indices[np.isin(keys, chosen)])


class PairedDataset(Dataset):
    """One split of a paired-data recording (schema PAIRED): what an RGB policy trains on.

    Items: rgb uint8 (H, W, 3) (or, with input_field="pointcloud", the stored float16 (808, 6) cloud
    under the same key "rgb"), student_obs float32, action float32, summary float32 (256,).
    `label_field` picks the stored field served as "action": `action` (the recording's own labels) or
    `depth_action` (an expert-driven recording's depth-policy labels on the same frames).
    The summary stays unnormalized here; the trainer normalizes it with train-split statistics.
    `input_field=None` serves no image (an empty "rgb": the blind student, policy.input=none).
    `fraction` < 1 keeps that fraction of the split's episodes (whole (env_id, episode) trajectories,
    chosen with `fraction_seed`), for the data-efficiency runs (policy.train_fraction).
    """

    FIELDS = ("rgb", "student_obs", "action", "summary")

    def __init__(self, recording: Path, split: str, input_field: Optional[str] = "rgb", label_field: str = "action",
                 fraction: float = 1.0, fraction_seed: int = 0):
        self.data = ShardReader(recording)
        self.indices = load_splits(recording)[split]
        if fraction < 1.0:
            self.indices = episode_subset(self.data, self.indices, fraction, fraction_seed)
        if input_field is not None and input_field not in self.data.fields:
            raise ValueError(f"{recording} has no {input_field!r} field (record with collect.store_pointcloud=true)")
        if label_field not in self.data.fields:
            raise ValueError(f"{recording} has no {label_field!r} field (depth_action needs collect.labels=expert)")
        self.input_field, self.label_field = input_field, label_field

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> Dict[str, torch.Tensor]:
        i = int(self.indices[k])
        item = {f: torch.from_numpy(np.array(self.data.get(f, i))) for f in ("student_obs", "summary")}
        item["action"] = torch.from_numpy(np.array(self.data.get(self.label_field, i)))
        item["rgb"] = (torch.zeros(0, dtype=torch.uint8) if self.input_field is None
                       else torch.from_numpy(np.array(self.data.get(self.input_field, i))))
        return item

    def field_stats(self, field: str, max_samples: int = 200_000, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Per-dimension mean and std of a vector field over (a sample of) this split."""
        rng = np.random.default_rng(seed)
        idx = self.indices if len(self.indices) <= max_samples else rng.choice(self.indices, max_samples, replace=False)
        x = np.stack([np.asarray(self.data.get(field, int(i)), np.float64) for i in np.sort(idx)])
        return x.mean(0).astype(np.float32), x.std(0).astype(np.float32)
