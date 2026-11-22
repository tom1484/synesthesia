import json
import pickle

import numpy as np
import pytest

from dml.data.shards import MANIFEST, ShardReader, ShardWriter
from dml.data.splits import load_splits, object_split

from conftest import OBJECTS, make_cache, make_recording


def test_round_trip_across_shards(tmp_path):
    root = make_recording(tmp_path / "rec", n_env=4, frames=6, shard_size=7)
    r = ShardReader(root)
    assert r.count == 24 and [s["count"] for s in r.manifest["shards"]] == [7, 7, 7, 3]
    assert r.fields["rgb"]["shape"] == [32, 32, 3] and r.fields["fingertip_pos"]["shape"] == [4, 3]
    steps = r.read("step")
    assert steps.tolist() == [f for f in range(6) for _ in range(4)]
    assert r.get("env_id", 9) == 1 and r.read("object_id", 5, 16).shape == (11,)
    with pytest.raises(IndexError):
        r.get("step", 24)


def test_reader_pickles_without_maps(tmp_path):
    r = ShardReader(make_recording(tmp_path / "rec"))
    r.get("rgb", 0)
    clone = pickle.loads(pickle.dumps(r))
    assert clone._maps == {} and np.array_equal(clone.get("rgb", 3), r.get("rgb", 3))


def test_writer_validates(tmp_path):
    w = ShardWriter(tmp_path / "f", "features")
    with pytest.raises(KeyError):
        w.add(tokens=np.zeros((2, 4, 4, 8), np.float16))
    with pytest.raises(TypeError):  # a different kind; float64 -> float16 is allowed
        w.add(tokens=np.zeros((2, 4, 4, 8), np.complex64), cls=np.zeros((2, 8), np.float16))
    with pytest.raises(ValueError):
        w.add(tokens=np.zeros((2, 4, 4), np.float16), cls=np.zeros((2, 8), np.float16))
    w.add(tokens=np.zeros((2, 4, 4, 8), np.float16), cls=np.zeros((2, 8), np.float16))
    with pytest.raises(ValueError):  # per-sample shape must stay fixed
        w.add(tokens=np.zeros((2, 5, 5, 8), np.float16), cls=np.zeros((2, 8), np.float16))


def test_finished_dataset_is_immutable(tmp_path):
    root = make_recording(tmp_path / "rec")
    assert (root / MANIFEST).exists()
    with pytest.raises(FileExistsError):
        ShardWriter(root, "images")


def test_splits_partition_objects_and_trajectories(tmp_path):
    root = make_recording(tmp_path / "rec", n_env=8, frames=6, heldout=("obj_d",))
    r = ShardReader(root)
    s = load_splits(root)
    all_idx = np.concatenate([s["train"], s["val"], s["test"]])
    assert sorted(all_idx.tolist()) == list(range(r.count))  # each sample in exactly one split
    obj = r.read("object_id")
    assert set(obj[s["test"]].tolist()) == {OBJECTS.index("obj_d")}
    assert OBJECTS.index("obj_d") not in set(obj[s["train"]].tolist()) | set(obj[s["val"]].tolist())
    traj = list(zip(r.read("env_id").tolist(), r.read("episode").tolist()))
    sets = {k: {traj[i] for i in v} for k, v in s.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    assert json.loads((root / "splits.json").read_text())["rule"]["heldout_objects"] == ["obj_d"]


def test_split_rejects_unknown_objects():
    with pytest.raises(ValueError):
        object_split(OBJECTS, np.zeros(2, int), np.zeros(2, int), np.zeros(2, int), ["nope"], 0.1, 0)


def test_distill_dataset_checks_cache_source(tmp_path):
    torch = pytest.importorskip("torch")
    from dml.data.datasets import DistillDataset
    rec = make_recording(tmp_path / "rec")
    cache = make_cache(rec, tmp_path / "rec.t")
    ds = DistillDataset(rec, {"t": cache}, "train")
    item = ds[0]
    assert item["rgb"].dtype == torch.uint8 and item["t"].shape == (16, 16, 8)
    other = make_recording(tmp_path / "other", frames=3)
    with pytest.raises(ValueError):
        DistillDataset(other, {"t": cache}, "train")



def test_bulk_read_keeps_no_maps_and_raises_file_limit(tmp_path):
    """A bulk read must not hold a map (a file descriptor) per shard: paired-data-v1's 625 shards ran
    past the open-file limit of 1,024 when collect read it back."""
    import resource
    root = make_recording(tmp_path / "rec", frames=6, shard_size=3)
    r = ShardReader(root)
    assert len(r.manifest["shards"]) > 1
    whole = r.read("env_id")
    assert len(whole) == r.count and r._maps == {}
    assert np.array_equal(whole[2:7], r.read("env_id", 2, 7))
    assert r.get("env_id", 5) == whole[5] and len(r._maps) == 1  # random access still caches
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert soft == hard or hard == resource.RLIM_INFINITY
