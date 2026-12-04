"""Train an RGB-and-touch policy by imitating the depth policy (Experiment Plan step 9). GPU, no Isaac Gym.

    train --name train_rgb_dino-da_act-3d_s1 -- python -m dml.stages.train_policy exp=rgb \
        policy.encoder=enc-dino-da-v1 policy.target=act-3d seed=1

Reads `paired-data` (schema PAIRED, its splits.json: train / val trajectories of the training shapes),
builds dml.policies.rgb.RGBPolicy, and minimizes upstream's BC loss on the depth policy's action means,
plus (target act-3d) `policy.summary_weight` times the 3D-summary loss on the fused vector
(dml/losses/policy.py). The student observation and the summary are normalized with train-split
statistics, stored in the checkpoint.

`policy.encoder`: `none` (random weights, trained only here: enc-none), `random-frozen` (random weights,
frozen: enc-random-frozen), or a pretrained encoder's name under /workspace/pretrained/<name>/ (its
`encoder.pth`: the `encoder.*` weights of a train_encoder checkpoint). `policy.freeze` fixes the encoder.

Checkpoints: last.pth (every epoch) and best.pth (lowest validation BC loss), each with the model, the
normalization statistics and the config needed to rebuild the policy for evaluation.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dml.data.datasets import PairedDataset
from dml.data.shards import manifest_digest
from dml.losses.policy import policy_loss
from dml.paths import dataset_dir, pretrained_dir
from dml.policies.rgb import RGBPolicy, load_encoder_weights
from dml.stages._main import Run, main
from dml.stages.train_encoder import save_atomic
from dml.tracking import Tracker


def build_policy(p, obs_dim: int, num_actions: int):
    if p.get("input", "rgb") == "none":  # the blind student (analysis plan, G1)
        from dml.policies.blind import BlindPolicy
        return BlindPolicy(obs_dim, num_actions, fusion_hidden=p.fusion_hidden, action_units=tuple(p.action_units))
    if p.get("input", "rgb") == "pointcloud":  # the matched-budget depth control (decision 0017)
        from dml.policies.pointcloud import PointCloudPolicy
        return PointCloudPolicy(obs_dim, num_actions, action_units=tuple(p.action_units),
                                obs_clamp=float(p.get("obs_clamp", 0.0) or 0.0))
    return RGBPolicy(obs_dim, num_actions, arch=p.arch, image_size=p.image_size, patch_size=p.patch_size,
                     token_dim=p.token_dim, fusion_hidden=p.fusion_hidden, action_units=tuple(p.action_units))


def init_encoder(model: RGBPolicy, p, run: Run) -> Dict[str, str]:
    if p.encoder in ("none", "random-frozen"):
        if p.encoder == "random-frozen" and not p.freeze:
            raise ValueError("policy.encoder=random-frozen needs policy.freeze=true")
        return {"encoder": p.encoder}
    path = pretrained_dir(p.encoder) / "encoder.pth"
    state = torch.load(path, map_location="cpu")
    if "state_dict" in state:  # train_encoder's encoder.pth: the ViT alone, with its arch
        if state.get("arch") != p.arch:
            raise ValueError(f"{path} is a {state.get('arch')} encoder; set policy.arch={state.get('arch')}")
        state = {f"encoder.{k}": v for k, v in state["state_dict"].items()}
    load_encoder_weights(model, state.get("model", state))
    run.log(f"encoder weights from {path}")
    return {"encoder": p.encoder, "encoder_file": str(path)}


def train_policy(run: Run) -> None:
    cfg, p = run.cfg, run.cfg.policy
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(cfg.device)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[p.amp]
    if device.type == "cpu":
        amp_dtype = None
    if p.target not in ("act", "act-3d"):
        raise ValueError(f"policy.target must be act or act-3d, got {p.target!r}")
    use_summary = p.target == "act-3d"

    recording = dataset_dir(p.dataset)
    kind = p.get("input", "rgb")
    if kind not in ("rgb", "pointcloud", "none"):
        raise ValueError(f"policy.input must be rgb, pointcloud or none, got {kind!r}")
    pc_input = kind == "pointcloud"
    if kind != "rgb" and (p.encoder != "none" or p.freeze):
        raise ValueError(f"policy.input={kind} has no pretrained encoder: use policy.encoder=none, freeze=false")
    if kind == "none" and p.target != "act":
        raise ValueError("policy.input=none (the blind student) has no image feature to match: use policy.target=act")
    label = p.get("label_field", "action")
    field = {"pointcloud": "pointcloud", "rgb": "rgb", "none": None}[kind]
    fraction = float(p.get("train_fraction", 1.0) or 1.0)
    data = {"train": PairedDataset(recording, "train", field, label, fraction=fraction),
            "val": PairedDataset(recording, "val", field, label)}
    if p.get("heldout_dataset"):  # the held-out shapes' recording (its test split), validated every epoch too
        data["heldout"] = PairedDataset(dataset_dir(p.heldout_dataset), "test", field, label)
    obs_dim = data["train"].data.fields["student_obs"]["shape"][0]
    num_actions = data["train"].data.fields[label]["shape"][0]
    model = build_policy(p, obs_dim, num_actions)
    inputs = {"paired": {"dataset": p.dataset, "manifest_digest": manifest_digest(recording), "label_field": label,
                         **({"train_fraction": fraction} if fraction < 1.0 else {})},
              **(init_encoder(model, p, run) if kind == "rgb" else {})}
    if p.freeze:
        model.freeze_encoder()

    obs_mean, obs_std = data["train"].field_stats("student_obs", seed=cfg.seed)
    sum_mean, sum_std = data["train"].field_stats("summary", seed=cfg.seed)
    model.set_obs_stats(torch.from_numpy(obs_mean), torch.from_numpy(obs_std))
    sum_mean_t = torch.from_numpy(sum_mean).to(device)
    sum_std_t = torch.from_numpy(sum_std).clamp(min=1e-5).to(device)
    model.to(device)
    run.write_inputs(inputs)
    n_train = sum(q.numel() for q in model.parameters() if q.requires_grad)
    run.log(f"{({'pointcloud': 'point-cloud control', 'none': 'blind student'}).get(kind, 'RGB policy')}: "
            f"{n_train / 1e6:.2f} M trainable parameters; target {p.target}"
            f"{f' (summary weight {p.summary_weight})' if use_summary else ''}; encoder {p.encoder}"
            f"{' frozen' if p.freeze else ''}; labels {label}; train {len(data['train'])}"
            f"{f' ({fraction:.0%} of episodes)' if fraction < 1.0 else ''}, val {len(data['val'])}"
            + (f", held-out {len(data['heldout'])}" if "heldout" in data else ""))

    workers = int(p.num_workers)
    args = dict(batch_size=p.batch_size, num_workers=workers, pin_memory=device.type == "cuda",
                persistent_workers=workers > 0)
    train_loader = DataLoader(data["train"], shuffle=True, drop_last=True, **args)
    val_loader = DataLoader(data["val"], shuffle=False, **args)
    heldout_loader = DataLoader(data["heldout"], shuffle=False, **args) if "heldout" in data else None

    params = [q for q in model.parameters() if q.requires_grad]
    decay = [q for q in params if q.ndim > 1]
    no_decay = [q for q in params if q.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": p.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=p.lr, betas=(0.9, 0.999))
    total = len(train_loader) * p.epochs
    warmup = max(1, int(p.warmup_ratio * total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    ckpt = run.dirs.ckpt_dir
    tracker = Tracker(run, ckpt / "tb")
    epoch, step, best = 0, 0, math.inf
    if (ckpt / "last.pth").exists():
        state = torch.load(ckpt / "last.pth", map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epoch, step, best = state["epoch"], state["step"], state["best"]
        run.log(f"resumed from epoch {epoch}")

    def batch_losses(batch) -> Dict[str, torch.Tensor]:
        rgb = batch["rgb"].to(device, non_blocking=True)
        obs = batch["student_obs"].to(device, non_blocking=True).float()
        action = batch["action"].to(device, non_blocking=True).float()
        target = (batch["summary"].to(device, non_blocking=True).float() - sum_mean_t) / sum_std_t
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(rgb, obs)
        out = {k: v.float() for k, v in out.items()}
        # the summary loss is always computed (logged for act too); it trains only for act-3d
        return policy_loss(out, action, target, p.summary_weight if use_summary else 0.0)

    @torch.no_grad()
    def validate(loader) -> Dict[str, float]:
        model.eval()
        sums, n = {}, 0
        for batch in loader:
            losses = batch_losses(batch)
            b = len(batch["rgb"])
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v) * b
            n += b
        model.train()
        return {k: v / max(n, 1) for k, v in sums.items()}

    model.train()
    val, heldout_curve = {}, []
    while epoch < p.epochs:
        for batch in train_loader:
            losses = batch_losses(batch)
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, p.max_grad_norm)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % p.log_every == 0:
                logged = {f"train/{k}": float(v) for k, v in losses.items()}
                logged["train/lr"] = scheduler.get_last_lr()[0]
                tracker.scalars(logged, step)
        epoch += 1
        every = int(p.get("val_every", 1) or 1)
        if epoch % every and epoch < p.epochs:
            continue  # policy.val_every: validate (and checkpoint) every few epochs, and after the last
        val = validate(val_loader)
        tracker.scalars({f"val/{k}": v for k, v in val.items()}, step)
        msg = f"epoch {epoch}/{p.epochs}: val bc {val['bc']:.4f}, summary cos {val['summary_cos']:.4f}"
        if heldout_loader is not None:
            held = validate(heldout_loader)
            tracker.scalars({f"heldout/{k}": v for k, v in held.items()}, step)
            heldout_curve.append({"epoch": epoch, **held})
            msg += f"; held-out bc {held['bc']:.4f}, summary cos {held['summary_cos']:.4f}"
        run.log(msg)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "epoch": epoch, "step": step,
                 "best": min(best, val["bc"]), "policy": OmegaConf.to_container(p, resolve=True),
                 "obs_dim": obs_dim, "num_actions": num_actions,
                 "summary_mean": sum_mean, "summary_std": sum_std}
        if val["bc"] < best:
            best = val["bc"]
            save_atomic(state, ckpt / "best.pth")
        save_atomic(state, ckpt / "last.pth")
        if epoch in set(p.get("save_epochs") or []):
            save_atomic(state, ckpt / f"epoch_{epoch}.pth")
    tracker.close()
    run.write_metrics({"val": val, "best_val_bc": best, "epochs": epoch, "steps": step,
                       **({"heldout_curve": heldout_curve} if heldout_curve else {})},
                      variant=f"{p.encoder}{'-frozen' if p.freeze else ''}_{p.target}", split="val")


if __name__ == "__main__":
    main("train_policy", train_policy)
