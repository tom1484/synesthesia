"""Record a dataset in the simulator. Needs Isaac Gym and a GPU.

    train --name D2p-collect-w0 -- python -m dml.stages.collect exp=D2p

Kind `images` (pretraining images, D2): the `driver` policy runs the task while
one camera per environment renders from a random viewpoint every `every` steps.
The object split is written right after recording, before any teacher feature.
"""
from __future__ import annotations

import dml.sim  # noqa: F401  (Isaac Gym before torch)

import numpy as np
from omegaconf import OmegaConf

from dml.data.shards import MANIFEST, ShardReader, ShardWriter, manifest_digest
from dml.data.splits import object_split, split_rule, write_splits
from dml.paths import dataset_dir, pretrained_dir
from dml.sim.cameras import RgbRig
from dml.sim.driver import PolicyDriver
from dml.sim.env import compose_upstream, make_task
from dml.sim.record import record_images
from dml.stages._main import Run, main


def save_preview(path, images: np.ndarray, columns: int = 8) -> None:
    """A grid of frames as PNG, for a quick look at camera placement."""
    from PIL import Image
    rows = int(np.ceil(len(images) / columns))
    h, w = images.shape[1:3]
    grid = np.zeros((rows * h, columns * w, 3), np.uint8)
    for k, image in enumerate(images):
        r, c = divmod(k, columns)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = image
    Image.fromarray(grid).save(path)


def collect(run: Run) -> None:
    cfg, c = run.cfg, run.cfg.collect
    if c.kind != "images":
        raise NotImplementedError(f"collect kind {c.kind!r}; only 'images' exists so far")
    out = dataset_dir(c.dataset)
    if (out / MANIFEST).exists():
        raise FileExistsError(f"{out} already exists; datasets are immutable, pick a new name")

    upstream = compose_upstream(list(cfg.task.upstream) + [
        f"task.env.numEnvs={c.num_envs}", f"seed={cfg.seed}", "headless=True",
        "++task.enableCameraSensors=True",  # keeps the graphics device; see dml.sim.cameras
    ])
    task = make_task(upstream)
    checkpoint = pretrained_dir(cfg.driver.name) / cfg.driver.checkpoint
    driver = PolicyDriver(upstream, task, checkpoint, stochastic=cfg.driver.stochastic)
    rig = RgbRig(task, cfg.cameras.width, cfg.cameras.height, cfg.cameras.fov)
    run.log(f"{task.num_envs} envs, objects {list(task.used_training_objects)}")

    writer = ShardWriter(out, "images", shard_size=c.shard_size)
    stats = record_images(task, driver.act, rig, writer, cfg.cameras, frames=c.frames, every=c.every,
                          warmup=c.warmup, seed=cfg.seed, log=run.log)
    objects = [str(o) for o in task.used_training_objects]
    writer.close(meta={
        "objects": objects,
        "task": OmegaConf.to_container(cfg.task, resolve=True),
        "cameras": OmegaConf.to_container(cfg.cameras, resolve=True),
        "driver": OmegaConf.to_container(cfg.driver, resolve=True),
        "collect": OmegaConf.to_container(c, resolve=True),
    })

    images = ShardReader(out)
    rule = split_rule(list(cfg.splits.heldout), cfg.splits.val_fraction, cfg.splits.seed)
    splits = object_split(objects, images.read("object_id"), images.read("env_id"), images.read("episode"),
                          cfg.splits.heldout, cfg.splits.val_fraction, cfg.splits.seed)
    write_splits(out, splits, {"name": cfg.splits.name, **rule})
    pick = np.random.default_rng(0).choice(images.count, size=min(32, images.count), replace=False)
    save_preview(run.artifact("figures/preview.png"), np.stack([images.get("rgb", int(i)) for i in sorted(pick)]))

    run.write_inputs({"driver": {"pretrained": cfg.driver.name, "checkpoint": cfg.driver.checkpoint}})
    counts = {k: int(len(v)) for k, v in splits.items()}
    run.log(f"wrote {images.count} images to {out}; splits {counts}; push with: data push {c.dataset}")
    run.write_metrics({"dataset": c.dataset, "manifest_digest": manifest_digest(out), "split_counts": counts,
                       **stats}, variant="images")


if __name__ == "__main__":
    main("collect", collect)
