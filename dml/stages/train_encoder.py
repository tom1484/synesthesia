"""Theia-style visual pretraining: distill teacher features into a from-scratch ViT.

    train --name V5-enc-vitt-s0 --ckpt-auto 600 -- python -m dml.stages.train_encoder exp=V5

Follows Theia's `train_rvfm.py` defaults (github.com/rai-opensource/theia):
random-init student, light-conv translator per teacher, targets normalized by the
cache's per-channel stats, loss 0.9 cos + 0.1 smooth-L1, AdamW (weight decay 0.01,
none on biases and norms), lr = base_lr * batch / 512, linear warmup over the first
10% of steps from 1% of the lr, then constant. No image augmentation.

Writes last.pth (resumable, every epoch), best.pth (lowest val loss) and encoder.pth
(the ViT alone, for downstream stages) to the checkpoint directory, TensorBoard
logs to tb/, and per-split losses to metrics.json. The same curves go to W&B when
a key is available (dml/tracking.py).
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader

from dml.data.datasets import DistillDataset, load_stats
from dml.data.shards import ShardReader, manifest_digest
from dml.encoders.student import DistillStudent
from dml.losses.distill import distill_loss
from dml.paths import dataset_dir
from dml.stages._main import Run, main
from dml.tracking import Tracker


def param_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
    return [{"params": no_decay, "weight_decay": 0.0}, {"params": decay, "weight_decay": weight_decay}]


def save_atomic(obj, path) -> None:
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Targets:
    """Moves teacher features to the device and normalizes them: (B, H, W, C) -> (B, H*W, C)."""

    def __init__(self, caches: Dict[str, object], device: torch.device):
        self.stats = {}
        for name, root in caches.items():
            mean, std = load_stats(root)
            self.stats[name] = (torch.from_numpy(mean).to(device), torch.from_numpy(std).to(device))

    def __call__(self, batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
        out = {}
        for name, (mean, std) in self.stats.items():
            x = batch[name].to(device, non_blocking=True).float()
            out[name] = ((x - mean) / std).flatten(1, 2)
        return out


@torch.no_grad()
def evaluate(model, loader, targets: Targets, device, amp_dtype) -> Dict[str, float]:
    model.eval()
    sums: Dict[str, float] = {}
    n = 0
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(rgb)
        losses = distill_loss(pred, targets(batch, device))
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v) * len(rgb)
        n += len(rgb)
    model.train()
    return {k: v / max(n, 1) for k, v in sums.items()}


def build(run: Run) -> Tuple[DistillStudent, Dict[str, DistillDataset], Dict[str, object]]:
    cfg, d = run.cfg, run.cfg.distill
    recording = dataset_dir(d.dataset)
    caches = {name: dataset_dir(f"{d.dataset}.{name}") for name in cfg.teachers}
    targets = {}
    for name, root in caches.items():
        h, w, c = ShardReader(root).fields["tokens"]["shape"]
        targets[name] = (c, h, w)
    model = DistillStudent(targets, arch=cfg.encoder.arch, image_size=cfg.encoder.image_size,
                           patch_size=cfg.encoder.patch_size, hidden_size_factor=d.translator_hidden_size_factor)
    datasets = {split: DistillDataset(recording, caches, split) for split in ("train", "val", "test")}
    inputs = {"recording": {"dataset": d.dataset, "manifest_digest": manifest_digest(recording)},
              "caches": {name: {"dataset": root.name, "manifest_digest": manifest_digest(root)}
                         for name, root in caches.items()}}
    return model, datasets, {"caches": caches, "inputs": inputs, "targets": targets}


def train_encoder(run: Run) -> None:
    cfg, d = run.cfg, run.cfg.distill
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(cfg.device)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[d.amp]
    if device.type == "cpu":
        amp_dtype = None

    model, datasets, info = build(run)
    model.to(device)
    run.write_inputs(info["inputs"])
    targets = Targets(info["caches"], device)
    n_params = sum(p.numel() for p in model.encoder.parameters())
    run.log(f"encoder {cfg.encoder.arch}: {n_params / 1e6:.2f} M parameters; targets {info['targets']}; "
            + ", ".join(f"{k} {len(v)}" for k, v in datasets.items()))

    workers = int(d.num_workers)
    loader_args = dict(batch_size=d.batch_size, num_workers=workers, pin_memory=device.type == "cuda",
                       persistent_workers=workers > 0)
    train_loader = DataLoader(datasets["train"], shuffle=True, drop_last=True, **loader_args)
    eval_loaders = {s: DataLoader(datasets[s], shuffle=False, **loader_args) for s in ("val", "test")}

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * d.epochs
    warmup = max(1, int(d.warmup_ratio * total_steps))
    lr = d.base_lr * d.batch_size / d.base_batch_size
    optimizer = torch.optim.AdamW(param_groups(model, d.weight_decay), lr=lr, betas=tuple(d.betas))
    start_factor = d.warmup_start_factor
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: start_factor + (1.0 - start_factor) * min(1.0, s / warmup))

    ckpt = run.dirs.ckpt_dir
    epoch, step, best = 0, 0, math.inf
    if (ckpt / "last.pth").exists():
        state = torch.load(ckpt / "last.pth", map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epoch, step, best = state["epoch"], state["step"], state["best"]
        run.log(f"resumed from {ckpt / 'last.pth'} at epoch {epoch}, step {step}")
    run.log(f"lr {lr:.2e}, {steps_per_epoch} steps/epoch, {total_steps} steps, warmup {warmup}")

    history = {}
    with Tracker(run, ckpt / "tb") as track:
        while epoch < d.epochs:
            model.train()
            t0, seen = time.time(), 0
            for batch in train_loader:
                rgb = batch["rgb"].to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    pred = model(rgb)
                losses = distill_loss(pred, targets(batch, device))
                optimizer.zero_grad(set_to_none=True)
                losses["main"].backward()
                optimizer.step()
                scheduler.step()
                step += 1
                seen += len(rgb)
                if step % d.log_every == 0:
                    rate = seen / (time.time() - t0)
                    track.scalars({**{f"train/{k}": float(v) for k, v in losses.items()},
                                   "train/lr": scheduler.get_last_lr()[0], "train/images_per_s": rate}, step)
                    run.log(f"epoch {epoch + 1} step {step}/{total_steps}: main {float(losses['main']):.4f} "
                            f"cos {float(losses['cos']):.4f} l1 {float(losses['l1']):.4f}, {rate:.0f} img/s")
            epoch += 1
            history = {s: evaluate(model, loader, targets, device, amp_dtype) for s, loader in eval_loaders.items()}
            track.scalars({f"{split}/{k}": v for split, m in history.items() for k, v in m.items()}, step)
            run.log(f"epoch {epoch}/{d.epochs}: " + ", ".join(
                f"{s} main {m['main']:.4f} cos {m['cos']:.4f}" for s, m in history.items()))
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "epoch": epoch, "step": step, "best": best,
                     "arch": cfg.encoder.arch, "targets": info["targets"]}
            if history["val"]["main"] < best:
                best = state["best"] = history["val"]["main"]
                save_atomic(state, ckpt / "best.pth")
            if epoch % d.save_every_epochs == 0 or epoch == d.epochs:
                save_atomic(state, ckpt / "last.pth")

        save_atomic({"arch": cfg.encoder.arch, "image_size": cfg.encoder.image_size,
                     "patch_size": cfg.encoder.patch_size, "state_dict": model.encoder.state_dict()},
                    ckpt / "encoder.pth")
        metrics = {"epochs": epoch, "steps": step, "best_val_main": best,
                   "encoder_parameters": n_params, "lr": lr, "batch_size": d.batch_size}
        for split, m in history.items():
            metrics.update({f"{split}/{k}": v for k, v in m.items()})
        track.summary(metrics)
    run.write_metrics(metrics, variant=cfg.encoder.arch, split="val,test")


if __name__ == "__main__":
    main("train_encoder", train_encoder)
