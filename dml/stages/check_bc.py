"""Inspection E (knowledge/plans/Results Inspection.md): a trained policy's BC error broken down by action
dimension and by shape, on paired datasets, and the size of its normalized observation. GPU, no Isaac Gym.

    python -m dml.stages.check_bc driver=rgb driver.run=<train_policy RUN_ID> \
        "check_bc.sets=[paired-expert-v1:val,paired-expert-heldout-v1:test]"

For each `dataset:split`: the BC error the training loss uses (squared error summed over actions, against the
label clamped to [-1, 1]), per action dimension and per shape, with the recorded label sigma per dimension
(the expert's learned sigma marks its untrained arm actions); and, for the normalized student observation,
the share of entries beyond 5 (RGB policies clamp there, the point-cloud control does not) and its largest
values. Dead inputs, the observation entries constant in the policy's training data (std at the normalizer's
floor, e.g. touch sensors that never fire on the training shapes): the share of samples where one departs
from its training value, the BC error on those samples and on the rest, and the BC error with the dead
entries reset to their training value (does an input the policy never saw vary explain the error?). The BC
error by the sample's step within its episode (the held-out sets record only the first 80 rounds per env).
Writes metrics.json.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from dml.data.shards import ShardReader
from dml.data.splits import load_splits
from dml.paths import dataset_dir, policy_checkpoint
from dml.stages._main import Run, main
from dml.stages.probe import load_pc_policy, load_rgb_policy, pick, read


STEP_BINS = ((0, 20), (20, 80), (80, 200), (200, 400), (400, 10 ** 6))  # simulation step within the episode


@torch.no_grad()
def check_bc(run: Run) -> None:
    cfg, k = run.cfg, run.cfg.check_bc
    device = torch.device(cfg.device)
    path = policy_checkpoint(cfg.driver)
    kind = cfg.driver.get("kind", "rgb")
    model, state = (load_rgb_policy if kind == "rgb" else load_pc_policy)(path, device)
    field = "rgb" if kind == "rgb" else "pointcloud"
    out: Dict[str, object] = {"policy": str(path)}
    for item in k.sets:
        name, split = str(item).split(":")
        root = dataset_dir(name)
        data = ShardReader(root)
        idx = pick(load_splits(root)[split], int(k.max_samples), cfg.seed)
        objects = list(data.meta.get("objects", [])) if hasattr(data, "meta") else []
        dead = torch.nonzero(model.obs_std <= 1e-4).flatten()
        mus, zs, resets, fires = [], [], [], []
        for s in range(0, len(idx), int(k.batch_size)):
            part = idx[s:s + int(k.batch_size)]
            x = torch.from_numpy(read(data, field, part)).to(device)
            obs = torch.from_numpy(read(data, "student_obs", part)).to(device).float()
            mus.append(model(x, obs)["mu"].float().cpu().numpy())
            zs.append(((obs - model.obs_mean) / model.obs_std).cpu().numpy())
            fires.append((obs[:, dead] - model.obs_mean[dead]).abs().gt(1e-6).any(1).cpu().numpy())
            reset = obs.clone()
            reset[:, dead] = model.obs_mean[dead]
            resets.append(model(x, reset)["mu"].float().cpu().numpy())
        mu, z = np.concatenate(mus), np.concatenate(zs)
        fire, mu_reset = np.concatenate(fires), np.concatenate(resets)
        label = np.clip(read(data, "action", idx), -1, 1)
        sq = (mu - label) ** 2
        err = sq.sum(1)
        obj = read(data, "object_id", idx).astype(int)
        step = read(data, "step", idx).astype(int)
        names = objects if objects else [str(i) for i in range(obj.max() + 1)]
        per_obj = {names[o]: float(sq[obj == o].sum(1).mean()) for o in np.unique(obj)}
        az = np.abs(z)
        worst = np.argsort(-az.max(0))[:5]
        out[f"{name}:{split}"] = {
            "count": int(len(idx)),
            "bc": float(sq.sum(1).mean()),
            "bc_median": float(np.median(sq.sum(1))),
            "bc_p99": float(np.quantile(sq.sum(1), 0.99)),
            "per_dim": [round(float(v), 5) for v in sq.mean(0)],
            "label_sigma_per_dim": [round(float(v), 3) for v in read(data, "action_sigma", idx).mean(0)],
            "mu_abs_max": float(np.abs(mu).max()),
            "mu_outside_1": float((np.abs(mu) > 1).mean()),
            "per_object": per_obj,
            "obs_z_beyond_5": float((az > 5).mean()),
            "obs_z_max": float(az.max()),
            "obs_z_worst_dims": {int(d): round(float(az[:, d].max()), 1) for d in worst},
            "dead_dims": [int(d) for d in dead.tolist()],
            "dead_fire_share": float(fire.mean()),
            "bc_dead_fire": float(err[fire].mean()) if fire.any() else None,
            "bc_dead_quiet": float(err[~fire].mean()) if (~fire).any() else None,
            "bc_dead_reset": float(((mu_reset - label) ** 2).sum(1).mean()),
            "per_object_dead_fire_share": {names[o]: float(fire[obj == o].mean()) for o in np.unique(obj)},
            # the held-out sets hold each env's first 80 recording rounds only: early-episode states
            "per_step": {f"{lo}-{hi}": {"count": int(m.sum()), "bc": float(err[m].mean())}
                         for lo, hi in STEP_BINS for m in [(step >= lo) & (step < hi)] if m.any()},
        }
        r = out[f"{name}:{split}"]
        run.log(f"{name}:{split}: bc {r['bc']:.4f} (median {r['bc_median']:.4f}, p99 {r['bc_p99']:.3f}); "
                f"|mu| max {r['mu_abs_max']:.1f}; obs |z|>5 {r['obs_z_beyond_5']:.4f}, max {r['obs_z_max']:.1f}; "
                f"{len(r['dead_dims'])} dead dims, firing in {r['dead_fire_share']:.3f} of samples "
                f"(bc {r['bc_dead_fire']} firing, {r['bc_dead_quiet']} quiet), bc with them reset {r['bc_dead_reset']:.4f}")
    run.write_metrics(out, variant="bc-breakdown")


if __name__ == "__main__":
    main("check_bc", check_bc)
