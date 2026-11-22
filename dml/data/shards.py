"""Sharded datasets: a directory of shards, each holding one `.npy` array per field.

    <name>/
      MANIFEST.json            kind, fields, shard list, meta; written last
      splits.json              recordings only (see dml.data.splits)
      shard-000000/<field>.npy
      shard-000001/<field>.npy

Readers memory-map the arrays, so random access needs no extra copy. A dataset
is complete only once MANIFEST.json exists, and it is never modified after that.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Sequence

import numpy as np

from dml.data.schema import SCHEMA_VERSION, SCHEMAS, Field, shape_matches

MANIFEST = "MANIFEST.json"


def write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def save_npy_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def read_manifest(root: Path) -> Dict[str, Any]:
    path = Path(root) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"{root} has no {MANIFEST}: missing or incomplete dataset")
    with open(path) as f:
        return json.load(f)


def manifest_digest(root: Path) -> str:
    """Short hash of a dataset's manifest, recorded by anything derived from it."""
    return hashlib.sha256((Path(root) / MANIFEST).read_bytes()).hexdigest()[:16]


class ShardWriter:
    """Buffers samples and writes them out `shard_size` at a time."""

    def __init__(self, root: Path, kind: str, shard_size: int = 1024, meta: Optional[Dict[str, Any]] = None,
                 omit: Sequence[str] = ()):
        """`omit`: schema fields this dataset leaves out (e.g. paired data without point clouds)."""
        self.root = Path(root)
        if (self.root / MANIFEST).exists():
            raise FileExistsError(f"{self.root} is a finished dataset; datasets are never modified")
        self.kind = kind
        unknown = set(omit) - set(SCHEMAS[kind])
        if unknown:
            raise KeyError(f"cannot omit fields not in the {kind} schema: {sorted(unknown)}")
        self.fields: Dict[str, Field] = {k: v for k, v in SCHEMAS[kind].items() if k not in set(omit)}
        self.shard_size = shard_size
        self.meta = dict(meta or {})
        self.shapes: Dict[str, Tuple[int, ...]] = {}
        self.shards: List[Dict[str, Any]] = []
        self._buf: Dict[str, List[np.ndarray]] = {k: [] for k in self.fields}
        self._buffered = 0
        self.root.mkdir(parents=True, exist_ok=True)

    def add(self, **arrays: np.ndarray) -> None:
        """Append a batch: every field of the schema, each with the same leading size."""
        if set(arrays) != set(self.fields):
            raise KeyError(f"expected fields {sorted(self.fields)}, got {sorted(arrays)}")
        sizes = {len(a) for a in arrays.values()}
        if len(sizes) != 1:
            raise ValueError(f"fields have different batch sizes: {sizes}")
        checked = {}
        for name, a in arrays.items():  # validate everything before buffering anything
            spec = self.fields[name]
            a = np.asarray(a)
            if np.dtype(spec.dtype) != a.dtype:
                if not np.can_cast(a.dtype, spec.dtype, casting="same_kind"):
                    raise TypeError(f"{name}: cannot store {a.dtype} as {spec.dtype}")
                a = a.astype(spec.dtype)
            shape = tuple(a.shape[1:])
            if not shape_matches(shape, spec.shape):
                raise ValueError(f"{name}: per-sample shape {shape} does not match schema {spec.shape}")
            if self.shapes.get(name, shape) != shape:
                raise ValueError(f"{name}: shape changed from {self.shapes[name]} to {shape}")
            checked[name] = a
        for name, a in checked.items():
            self.shapes[name] = tuple(a.shape[1:])
            self._buf[name].append(a)
        self._buffered += sizes.pop()
        while self._buffered >= self.shard_size:
            self._flush(self.shard_size)

    def _flush(self, n: int) -> None:
        shard = "shard-%06d" % len(self.shards)
        (self.root / shard).mkdir(exist_ok=True)
        for name in self.fields:
            data = np.concatenate(self._buf[name]) if len(self._buf[name]) > 1 else self._buf[name][0]
            save_npy_atomic(self.root / shard / (name + ".npy"), np.ascontiguousarray(data[:n]))
            self._buf[name] = [data[n:]] if len(data) > n else []
        self._buffered -= n
        self.shards.append({"dir": shard, "count": n})

    def close(self, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Write the remaining samples and MANIFEST.json. Returns the manifest."""
        if self._buffered:
            self._flush(self._buffered)
        manifest = {
            "kind": self.kind,
            "schema_version": SCHEMA_VERSION,
            "count": sum(s["count"] for s in self.shards),
            "fields": {k: {"dtype": f.dtype, "shape": list(self.shapes.get(k, f.shape))}
                       for k, f in self.fields.items()},
            "shards": self.shards,
            "meta": {**self.meta, **(meta or {})},
            "producer": {"run_id": os.environ.get("MLINFRA_RUN_ID", "local"),
                         "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        }
        write_json_atomic(self.root / MANIFEST, manifest)
        return manifest


def raise_open_file_limit() -> None:
    """Raise this process's soft open-file limit to its hard limit (Unix). Random access keeps one memory
    map, and so one file descriptor, per (shard, field) in use; paired-data-v1 has 625 shards."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard == resource.RLIM_INFINITY or hard > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (ImportError, ValueError, OSError):
        pass


class ShardReader:
    """Random access to a finished dataset. Arrays are memory-mapped lazily, per process."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = read_manifest(self.root)
        self.count: int = self.manifest["count"]
        counts = [s["count"] for s in self.manifest["shards"]]
        self.starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self._maps: Dict[Tuple[int, str], np.ndarray] = {}
        raise_open_file_limit()

    def __len__(self) -> int:
        return self.count

    def __getstate__(self) -> Dict[str, Any]:
        # DataLoader workers reopen their own memory maps instead of receiving copies.
        state = dict(self.__dict__)
        state["_maps"] = {}
        return state

    @property
    def fields(self) -> Dict[str, Dict[str, Any]]:
        return self.manifest["fields"]

    @property
    def meta(self) -> Dict[str, Any]:
        return self.manifest["meta"]

    def shard_array(self, shard: int, field: str) -> np.ndarray:
        key = (shard, field)
        if key not in self._maps:
            path = self.root / self.manifest["shards"][shard]["dir"] / (field + ".npy")
            self._maps[key] = np.load(path, mmap_mode="r")
        return self._maps[key]

    def locate(self, index: int) -> Tuple[int, int]:
        if not 0 <= index < self.count:
            raise IndexError(index)
        shard = int(np.searchsorted(self.starts, index, side="right")) - 1
        return shard, int(index - self.starts[shard])

    def get(self, field: str, index: int) -> np.ndarray:
        shard, local = self.locate(index)
        return self.shard_array(shard, field)[local]

    def read(self, field: str, start: int = 0, stop: Optional[int] = None) -> np.ndarray:
        """Samples [start, stop) of one field as a regular array (copied out of the maps)."""
        stop = self.count if stop is None else stop
        parts = []
        for s in range(len(self.manifest["shards"])):
            lo, hi = max(start, self.starts[s]), min(stop, self.starts[s + 1])
            if lo < hi:
                # a bulk read copies and lets the map go: caching every shard's map would hold one file
                # descriptor per (shard, field), past the usual limit of 1,024 on a large dataset
                path = self.root / self.manifest["shards"][s]["dir"] / (field + ".npy")
                arr = self._maps.get((s, field))
                arr = np.load(path, mmap_mode="r") if arr is None else arr
                parts.append(np.array(arr[lo - self.starts[s]:hi - self.starts[s]]))
                del arr
        if not parts:
            spec = self.fields[field]
            return np.zeros((0, *spec["shape"]), dtype=spec["dtype"])
        return np.concatenate(parts)
