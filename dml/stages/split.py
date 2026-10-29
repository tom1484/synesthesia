"""Write splits.json for a local recording that has none (collect normally does this).

    python -m dml.stages.split collect.dataset=<name> [splits=<config>]

Run it before any teacher feature is computed and before `data push`.
"""
from __future__ import annotations

from dml.data.shards import ShardReader
from dml.data.splits import object_split, split_rule, write_splits
from dml.paths import dataset_dir
from dml.stages._main import Run, main


def split(run: Run) -> None:
    cfg = run.cfg
    root = dataset_dir(cfg.collect.dataset)
    images = ShardReader(root)
    splits = object_split(images.meta["objects"], images.read("object_id"), images.read("env_id"),
                          images.read("episode"), cfg.splits.heldout, cfg.splits.val_fraction, cfg.splits.seed)
    rule = split_rule(list(cfg.splits.heldout), cfg.splits.val_fraction, cfg.splits.seed)
    write_splits(root, splits, {"name": cfg.splits.name, **rule})
    run.log(f"{root}: " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))


if __name__ == "__main__":
    main("split", split)
