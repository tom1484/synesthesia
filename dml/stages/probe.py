"""Representation analysis (Paper Plan 3.3) and encoder checks (Experiment Plan step 7). GPU, no Isaac Gym.

    train --name probe_rgb_dino-da_act-3d_s1 -- python -m dml.stages.probe probe.kind=policy \
        driver=rgb driver.run=<train_policy RUN_ID>

`probe.kind`:
- `policy`: an RGB policy (`driver`, a train_policy checkpoint). Its fused vectors on `probe.fit_dataset`
  (paired-data, train split) fit linear probes that are scored on `probe.test_dataset` (paired data
  recorded on the held-out shapes). Also the cosine agreement between the fused vector and the depth
  policy's 3D summary (normalized with the policy's training statistics) on the held-out data.
- `depth`: the same probes on the depth policy's stored 3D summaries: the reference.
- `pc`: a point-cloud control (`driver=pc`, a train_policy checkpoint with policy.input=pointcloud): its
  PointNet output on the stored point clouds, as `policy` (agreement included).
- `obs`: the probes on the student observation alone (joints, touch, task information): the baseline that
  every fused vector contains, so what a policy adds over it is what its vision contributes.
- `encoder`: a pretrained encoder (`probe.encoder`, under pretrained/<name>/encoder.pth; `none` for
  random weights) on pretrain-images (`collect.dataset`): features are its patch tokens averaged over a
  2 x 2 grid plus [CLS]; fitted on the train split, scored on the test split (held-out shapes).

Writes metrics.json: R^2 per target (object position, orientation, object relative to the fingertips, spin angle)
on fit and test data, the agreement for `policy` and `pc`, and for `policy`, `pc` and `obs` the R^2 of a linear
readout of the depth policy's 3D summary (agreement that does not need shared coordinates).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from dml.data.shards import ShardReader, manifest_digest
from dml.data.splits import load_splits
from dml.paths import dataset_dir, policy_checkpoint, pretrained_dir
from dml.probes.linear import cosine_agreement, geometry_targets, probe_scores
from dml.stages._main import Run, main


def pick(indices: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if len(indices) <= n:
        return np.sort(indices)
    return np.sort(np.random.default_rng(seed).choice(indices, n, replace=False))


def read(data: ShardReader, field: str, idx: np.ndarray) -> np.ndarray:
    return np.stack([np.asarray(data.get(field, int(i))) for i in idx])


def targets(data: ShardReader, idx: np.ndarray) -> Dict[str, np.ndarray]:
    return geometry_targets(read(data, "object_pos", idx), read(data, "object_quat", idx),
                            read(data, "fingertip_pos", idx))


@torch.no_grad()
def batched(fn, data: ShardReader, idx: np.ndarray, fields, batch: int, device) -> np.ndarray:
    out = []
    for s in range(0, len(idx), batch):
        part = idx[s:s + batch]
        tensors = [torch.from_numpy(read(data, f, part)).to(device) for f in fields]
        out.append(fn(*tensors).float().cpu().numpy())
    return np.concatenate(out)


def load_rgb_policy(path, device) -> Tuple[torch.nn.Module, dict]:
    from types import SimpleNamespace
    from dml.policies.rgb import RGBPolicy
    state = torch.load(path, map_location="cpu")
    p = SimpleNamespace(**state["policy"])
    model = RGBPolicy(state["obs_dim"], state["num_actions"], arch=p.arch, image_size=p.image_size,
                      patch_size=p.patch_size, token_dim=p.token_dim, fusion_hidden=p.fusion_hidden,
                      action_units=tuple(p.action_units))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def load_pc_policy(path, device) -> Tuple[torch.nn.Module, dict]:
    from dml.policies.pointcloud import PointCloudPolicy
    state = torch.load(path, map_location="cpu")
    model = PointCloudPolicy(state["obs_dim"], state["num_actions"], action_units=tuple(state["policy"]["action_units"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def probe(run: Run) -> None:
    cfg, pc = run.cfg, run.cfg.probe
    device = torch.device(cfg.device)
    metrics: Dict[str, object] = {"kind": pc.kind}
    if pc.kind in ("policy", "pc", "depth", "obs"):
        fit_root, test_root = dataset_dir(pc.fit_dataset), dataset_dir(pc.test_dataset)
        fit, test = ShardReader(fit_root), ShardReader(test_root)
        fit_idx = pick(load_splits(fit_root)["train"], pc.max_fit, cfg.seed)
        test_idx = pick(np.arange(test.count), pc.max_test, cfg.seed)
        inputs = {"fit": {"dataset": pc.fit_dataset, "manifest_digest": manifest_digest(fit_root)},
                  "test": {"dataset": pc.test_dataset, "manifest_digest": manifest_digest(test_root)}}
        if pc.kind in ("policy", "pc"):
            path = policy_checkpoint(cfg.driver)
            if pc.kind == "policy":
                model, state = load_rgb_policy(path, device)
                fields = ("rgb", "student_obs")
            else:
                model, state = load_pc_policy(path, device)
                fields = ("pointcloud", "student_obs")
            inputs["policy"] = str(path)

            def features(data, idx):
                return batched(lambda x, obs: model(x, obs.float())["fused"], data, idx,
                               fields, pc.batch_size, device)
            x_fit, x_test = features(fit, fit_idx), features(test, test_idx)
            summary = (read(test, "summary", test_idx) - state["summary_mean"]) / np.maximum(state["summary_std"], 1e-5)
            metrics["agreement_test"] = cosine_agreement(x_test, summary)
            metrics["agreement_fit"] = cosine_agreement(
                x_fit, (read(fit, "summary", fit_idx) - state["summary_mean"]) / np.maximum(state["summary_std"], 1e-5))
        elif pc.kind == "obs":
            x_fit, x_test = read(fit, "student_obs", fit_idx), read(test, "student_obs", test_idx)
        else:
            x_fit, x_test = read(fit, "summary", fit_idx), read(test, "summary", test_idx)
        if pc.get("with_obs", False) and pc.kind in ("depth", "pc"):
            # The RGB fused vector already contains the student observation; the depth summary and the
            # PointNet output do not, so this puts them on the same footing.
            x_fit = np.concatenate([x_fit, read(fit, "student_obs", fit_idx)], axis=1)
            x_test = np.concatenate([x_test, read(test, "student_obs", test_idx)], axis=1)
            metrics["with_obs"] = True
        metrics["probes"] = probe_scores(x_fit, targets(fit, fit_idx), x_test, targets(test, test_idx))
        if pc.kind != "depth" and not metrics.get("with_obs"):
            # Cosine agreement needs the two vectors in the same coordinates, which only the 3D-summary
            # target asks for, so an actions-only policy scores about 0 whatever it holds. A linear readout
            # of the summary (each entry standardized on the fit data, R^2 pooled) does not need that.
            s_fit, s_test = read(fit, "summary", fit_idx), read(test, "summary", test_idx)
            mu, sd = s_fit.mean(0), s_fit.std(0)
            keep = sd > 1e-6
            metrics["summary_readout"] = probe_scores(
                x_fit, {"summary": (s_fit[:, keep] - mu[keep]) / sd[keep]},
                x_test, {"summary": (s_test[:, keep] - mu[keep]) / sd[keep]})["summary"]
            metrics["summary_readout"]["entries"] = int(keep.sum())
        metrics["counts"] = {"fit": int(len(fit_idx)), "test": int(len(test_idx))}
    elif pc.kind == "encoder":
        from dml.encoders.vit import ViT
        root = dataset_dir(cfg.collect.dataset)
        data, splits = ShardReader(root), load_splits(root)
        enc = ViT(cfg.encoder.arch, image_size=cfg.encoder.image_size, patch_size=cfg.encoder.patch_size)
        inputs = {"images": {"dataset": cfg.collect.dataset, "manifest_digest": manifest_digest(root)},
                  "encoder": pc.encoder}
        if pc.encoder != "none":
            path = pretrained_dir(pc.encoder) / "encoder.pth"
            state = torch.load(path, map_location="cpu")
            if "state_dict" in state:  # train_encoder's encoder.pth: the ViT alone, with its arch
                if state.get("arch") != cfg.encoder.arch:
                    raise ValueError(f"{path} is a {state.get('arch')} encoder; set encoder.arch={state.get('arch')}")
                weights = state["state_dict"]
            else:
                state = state.get("model", state)
                weights = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
            enc.load_state_dict(weights, strict=True)
            inputs["encoder_file"] = str(path)
        enc.to(device).eval()
        g = enc.grid

        def feats(rgb):
            tokens = enc(rgb)
            grid = tokens[:, 1:].transpose(1, 2).reshape(len(rgb), -1, g, g)
            pooled = torch.nn.functional.adaptive_avg_pool2d(grid, 2).flatten(1)
            return torch.cat([tokens[:, 0], pooled], dim=1)
        fit_idx = pick(splits["train"], pc.max_fit, cfg.seed)
        test_idx = pick(splits["test"], pc.max_test, cfg.seed)
        x_fit = batched(feats, data, fit_idx, ("rgb",), pc.batch_size, device)
        x_test = batched(feats, data, test_idx, ("rgb",), pc.batch_size, device)
        metrics["probes"] = probe_scores(x_fit, targets(data, fit_idx), x_test, targets(data, test_idx))
        metrics["counts"] = {"fit": int(len(fit_idx)), "test": int(len(test_idx))}
    else:
        raise ValueError(f"probe.kind {pc.kind!r}")
    run.log(f"probe {pc.kind}: {metrics}")
    run.write_inputs(inputs)
    run.write_metrics(metrics, variant=pc.kind, split="heldout-objects")


if __name__ == "__main__":
    main("probe", probe)
