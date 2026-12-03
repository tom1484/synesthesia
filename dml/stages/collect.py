"""Record a dataset in the simulator. Needs Isaac Gym and a GPU.

    train --name D2p-collect-w0 -- python -m dml.stages.collect exp=D2p

Kind `images` (pretrain-images, step 6): the `driver` policy runs the task while one camera per
environment renders every `every` steps: from the policy camera's pose for the first
`cameras.policy_fraction` of the envs, from a fresh random viewpoint for the rest.

Kind `paired` (paired-data, step 8): the depth policy (`depth`, a BC checkpoint) drives the task with the
point-cloud inputs on (task=axis_x_pc) and the policy camera (cameras=policy); see
dml.sim.record.record_paired.

Every image has the fixed colors (`colors`). The object split is written right after recording, before
any teacher feature.
"""
from __future__ import annotations

import dml.sim  # noqa: F401  (Isaac Gym before torch)

import numpy as np
from omegaconf import OmegaConf

from dml.data.shards import MANIFEST, ShardReader, ShardWriter, manifest_digest
from dml.data.splits import object_split, split_rule, write_splits
from dml.paths import dataset_dir, policy_checkpoint
from dml.sim.cameras import apply_fixed_colors, make_rig, policy_camera_poses, policy_rgb_overrides
from dml.sim.driver import PolicyDriver, driver_inputs
from dml.sim.env import compose_upstream, make_task
from dml.sim.record import record_images, record_paired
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


SET_C = ["set_obj1_regular_block", "set_obj2_block", "set_obj3_block", "set_obj4_block", "set_obj5_block",
         "set_obj6_block_corner", "set_obj7_block", "set_obj8_short_block", "set_obj9_thin_block",
         "set_obj10_thin_block_corner", "set_obj11_cylinder", "set_obj12_cylinder_corner",
         "set_obj13_irregular_block", "set_obj14_irregular_block_cross", "set_obj15_irregular_block_time",
         "set_obj16_cylinder_axis"]


def object_subset_override(objects: str, heldout):
    """`all` (upstream's draw over set C), `train` (the 12 training shapes) or `heldout` (the 4 others),
    as a task.env.objectSubset override (the dml object-selection patch)."""
    if objects == "all":
        return []
    names = [o for o in SET_C if (o in heldout) == (objects == "heldout")]
    if objects not in ("train", "heldout") or not names:
        raise ValueError(f"collect.objects must be all, train or heldout, got {objects!r}")
    return ["task.env.objectSubset=[" + ",".join(names) + "]"]


def collect(run: Run) -> None:
    cfg, c = run.cfg, run.cfg.collect
    if c.kind not in ("images", "paired"):
        raise NotImplementedError(f"collect kind {c.kind!r}")
    out = dataset_dir(c.dataset)
    if (out / MANIFEST).exists():
        raise FileExistsError(f"{out} already exists; datasets are immutable, pick a new name")

    labels = c.get("labels", "depth")
    if labels not in ("depth", "expert"):
        raise ValueError(f"collect.labels must be depth or expert, not {labels!r}")
    policy_cfg = cfg.driver if c.kind == "images" else cfg.depth
    extra = list(cfg.driver.get("upstream", [])) if c.kind == "paired" and labels == "expert" else []
    upstream = compose_upstream(list(cfg.task.upstream) + list(policy_cfg.get("upstream", [])) + extra + [
        f"task.env.numEnvs={c.num_envs}", f"seed={cfg.seed}", "headless=True",
        "++task.enableCameraSensors=True",  # keeps the graphics device; see dml.sim.cameras
    ] + object_subset_override(c.objects, list(cfg.splits.heldout)) + policy_rgb_overrides(cfg.cameras))
    task = make_task(upstream)
    rig = make_rig(task, cfg.cameras)
    groups = apply_fixed_colors(task, OmegaConf.to_container(cfg.colors, resolve=True))
    run.log(f"{task.num_envs} envs, objects {list(task.used_training_objects)}; colored bodies {groups}")

    if c.kind == "images":
        driver = PolicyDriver(upstream, task, policy_checkpoint(cfg.driver), stochastic=cfg.driver.stochastic)
        inputs = {"driver": driver_inputs(cfg.driver)}
        writer = ShardWriter(out, "images", shard_size=c.shard_size)
        stats = record_images(task, driver.act, rig, writer, cfg.cameras, frames=c.frames, every=c.every,
                              warmup=c.warmup, seed=cfg.seed, log=run.log)
    else:
        from dml.sim.depth_policy import DepthPolicy
        if cfg.cameras.get("kind") != "policy":
            raise ValueError("paired data uses the policy camera; set cameras=policy")
        depth = DepthPolicy(upstream, task, policy_checkpoint(cfg.depth), stochastic=cfg.depth.stochastic,
                            action_sigma=cfg.depth.get("action_sigma"))
        inputs = {"depth": driver_inputs(cfg.depth)}
        expert = None
        if labels == "expert":  # the expert drives and labels; the depth policy gives the 3D summary
            expert = PolicyDriver(upstream, task, policy_checkpoint(cfg.driver), stochastic=cfg.driver.stochastic)
            inputs["expert"] = driver_inputs(cfg.driver)
            run.log(f"labels: {cfg.driver.name}'s actions (it drives, stochastic={cfg.driver.stochastic})")
        cam_pos, cam_quat = policy_camera_poses(task.num_envs, cfg.cameras.shift_m, cfg.cameras.turn_deg,
                                                np.random.default_rng(cfg.cameras.shift_seed))
        jitter = float(cfg.cameras.get("jitter_m", 0.0) or 0.0)
        if jitter:  # see cameras/policy.yaml: each env's camera off by N(0, jitter) in x and y, fixed
            rng = np.random.default_rng(cfg.cameras.get("jitter_seed", 0))
            cam_pos = cam_pos.copy()
            cam_pos[:, :2] += (jitter * rng.normal(size=(len(cam_pos), 2))).astype(cam_pos.dtype)
            off = np.linalg.norm(cam_pos[:, :2] - policy_camera_poses(1)[0][0, :2], axis=1)
            run.log(f"policy camera jitter N(0, {jitter} m) in x and y per env: offset {off.mean() * 100:.2f} cm "
                    f"mean, {off.max() * 100:.2f} cm max")
        rig.set_transforms(cam_pos, cam_quat)
        omit = ([] if c.store_pointcloud else ["pointcloud"]) + ([] if expert is not None else ["depth_action"])
        writer = ShardWriter(out, "paired", shard_size=c.shard_size, omit=tuple(omit))
        stats = record_paired(task, depth, rig, writer, cam_pos, cam_quat, frames=c.frames, every=c.every,
                              warmup=c.warmup, store_pointcloud=c.store_pointcloud, log=run.log,
                              expert=expert)
    objects = [str(o) for o in task.used_training_objects]
    writer.close(meta={
        "objects": objects,
        "task": OmegaConf.to_container(cfg.task, resolve=True),
        "cameras": OmegaConf.to_container(cfg.cameras, resolve=True),
        "driver": OmegaConf.to_container(cfg.driver if c.kind == "images" else cfg.depth, resolve=True),
        **({"expert": OmegaConf.to_container(cfg.driver, resolve=True)} if expert is not None else {}),
        "colors": OmegaConf.to_container(cfg.colors, resolve=True),
        "collect": OmegaConf.to_container(c, resolve=True),
    })

    images = ShardReader(out)  # (or paired samples)
    rule = split_rule(list(cfg.splits.heldout), cfg.splits.val_fraction, cfg.splits.seed)
    splits = object_split(objects, images.read("object_id"), images.read("env_id"), images.read("episode"),
                          cfg.splits.heldout, cfg.splits.val_fraction, cfg.splits.seed)
    write_splits(out, splits, {"name": cfg.splits.name, **rule})
    pick = np.random.default_rng(0).choice(images.count, size=min(32, images.count), replace=False)
    save_preview(run.artifact("figures/preview.png"), np.stack([images.get("rgb", int(i)) for i in sorted(pick)]))

    run.write_inputs(inputs)
    counts = {k: int(len(v)) for k, v in splits.items()}
    run.log(f"wrote {images.count} images to {out}; splits {counts}; push with: data push {c.dataset}")
    run.write_metrics({"dataset": c.dataset, "manifest_digest": manifest_digest(out), "split_counts": counts,
                       **stats}, variant=c.kind)


if __name__ == "__main__":
    main("collect", collect)
