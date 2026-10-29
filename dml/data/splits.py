"""Object and trajectory splits, stored as splits.json inside a recording.

- **test:** every sample of a held-out object. No stage trains on these.
- **val:** whole trajectories of training objects, chosen at random.
- **train:** everything else.

A trajectory is (env_id, episode), so adjacent frames never straddle splits.
Splits are written before any teacher feature is computed and never change.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from dml.data.shards import write_json_atomic

SPLITS = "splits.json"
NAMES = ("train", "val", "test")


def object_split(objects: Sequence[str], object_id: np.ndarray, env_id: np.ndarray, episode: np.ndarray,
                 heldout: Sequence[str], val_fraction: float, seed: int) -> Dict[str, np.ndarray]:
    """Sample indices of each split. `objects[object_id[i]]` names the object of sample i."""
    objects = list(objects)
    unknown = sorted(set(heldout) - set(objects))
    if unknown:
        raise ValueError(f"held-out objects not in this recording's object set: {unknown}")
    heldout_ids = [objects.index(name) for name in heldout]
    is_test = np.isin(object_id, heldout_ids)

    # Choose validation trajectories among the training objects' trajectories.
    traj = env_id.astype(np.int64) * (1 << 32) + episode.astype(np.int64)
    candidates = np.unique(traj[~is_test])
    rng = np.random.default_rng(seed)
    n_val = int(round(val_fraction * len(candidates)))
    val_traj = rng.choice(candidates, size=n_val, replace=False) if n_val else np.zeros(0, np.int64)
    is_val = ~is_test & np.isin(traj, val_traj)

    index = np.arange(len(object_id))
    return {"train": index[~is_test & ~is_val], "val": index[is_val], "test": index[is_test]}


def write_splits(root: Path, splits: Dict[str, np.ndarray], rule: Dict[str, Any]) -> None:
    path = Path(root) / SPLITS
    if path.exists():
        raise FileExistsError(f"{path} exists; splits never change once written")
    write_json_atomic(path, {
        "rule": rule,
        "counts": {k: int(len(splits[k])) for k in NAMES},
        **{k: [int(i) for i in splits[k]] for k in NAMES},
    })


def load_splits(root: Path) -> Dict[str, np.ndarray]:
    path = Path(root) / SPLITS
    if not path.exists():
        raise FileNotFoundError(f"{root} has no {SPLITS}; run the split stage before using it")
    with open(path) as f:
        data = json.load(f)
    return {k: np.asarray(data[k], dtype=np.int64) for k in NAMES}


def split_rule(heldout: List[str], val_fraction: float, seed: int) -> Dict[str, Any]:
    return {"heldout_objects": list(heldout), "val_fraction": val_fraction, "seed": seed,
            "trajectory": "(env_id, episode)"}
