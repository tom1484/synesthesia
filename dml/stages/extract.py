"""Compute frozen-teacher features for a recording. Runs in the feature-extraction
environment (Python 3.11 with transformers), on a GPU:

    train --name V5-extract -- python-feat -m dml.stages.extract exp=V5

Each teacher in `teachers` gets its own cache dataset `<recording>.<teacher>`, with
samples in the recording's order, tokens stored as float16, and `stats.npz`: the
per-channel mean and std of the train-split tokens, which Theia uses to normalize
distillation targets. Existing caches are skipped, never overwritten.
"""
from __future__ import annotations

import numpy as np
import torch

from dml.data.datasets import STATS
from dml.data.shards import MANIFEST, ShardReader, ShardWriter, manifest_digest
from dml.data.splits import load_splits
from dml.paths import dataset_dir
from dml.stages._main import Run, main
from dml.teachers import load_teacher

FLOAT16_MAX = 65504.0


def extract_one(run: Run, name: str, spec, images: ShardReader, is_train: np.ndarray, source: dict) -> dict:
    e = run.cfg.extract
    out = dataset_dir(f"{e.dataset}.{name}")
    if (out / MANIFEST).exists():
        run.log(f"{out.name} exists, skipping")
        return {"skipped": True}
    teacher = load_teacher(spec.kind, spec.model_id, run.cfg.device)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[e.dtype]
    writer = ShardWriter(out, "features", shard_size=images.manifest["shards"][0]["count"])
    total, sq, n_tokens = None, None, 0
    for start in range(0, images.count, e.batch_size):
        stop = min(start + e.batch_size, images.count)
        rgb = torch.from_numpy(images.read("rgb", start, stop))
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            tokens, cls = teacher(rgb)
        if not (torch.isfinite(tokens).all() and tokens.abs().max() < FLOAT16_MAX):
            raise FloatingPointError(f"{name}: tokens of samples {start}-{stop} do not fit float16")
        train = torch.from_numpy(is_train[start:stop]).to(tokens.device)
        flat = tokens[train].reshape(-1, tokens.shape[-1]).double()
        total = flat.sum(0) if total is None else total + flat.sum(0)
        sq = (flat * flat).sum(0) if sq is None else sq + (flat * flat).sum(0)
        n_tokens += len(flat)
        writer.add(tokens=tokens.half().cpu().numpy(), cls=cls.half().cpu().numpy())
        if (start // e.batch_size) % 50 == 0:
            run.log(f"{name}: {stop}/{images.count}")
    mean = total / n_tokens
    std = ((sq - n_tokens * mean * mean) / (n_tokens - 1)).clamp_min(0).sqrt()
    np.savez(out / STATS, mean=mean.float().cpu().numpy(), std=std.float().cpu().numpy(), n_tokens=n_tokens)
    manifest = writer.close(meta={"teacher": teacher.describe(), "compute_dtype": e.dtype, "source": source,
                                  "stats": f"{STATS}: per-channel mean/std over train-split tokens"})
    run.log(f"{out.name}: {manifest['count']} samples, tokens {manifest['fields']['tokens']['shape']}")
    return {"dataset": out.name, "manifest_digest": manifest_digest(out),
            "tokens_shape": manifest["fields"]["tokens"]["shape"]}


def extract(run: Run) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    e = run.cfg.extract
    root = dataset_dir(e.dataset)
    images = ShardReader(root)
    splits = load_splits(root)  # refuses to run before the split exists
    is_train = np.zeros(images.count, bool)
    is_train[splits["train"]] = True
    source = {"dataset": e.dataset, "manifest_digest": manifest_digest(root), "count": images.count}
    results = {name: extract_one(run, name, spec, images, is_train, source) for name, spec in run.cfg.teachers.items()}
    run.write_inputs({"recording": source,
                      "teachers": {k: dict(v) for k, v in run.cfg.teachers.items()}})
    run.write_metrics({"caches": results}, variant=",".join(run.cfg.teachers))


if __name__ == "__main__":
    main("extract", extract)
