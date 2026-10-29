"""Torch Datasets over recordings and their teacher feature caches."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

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
