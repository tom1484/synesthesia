"""Fit the summary predictor (dml.policies.summary_predictor; analysis plan G2): the depth policy's 3D summary
from the student observation, on a depth-driven paired recording (fit_summary.dataset, its train split;
early stopping on val), reported on val and on the held-out shapes' recording.

    python -m dml.stages.fit_summary fit_summary.dataset=paired-data-v1.obs-summary

Only `student_obs` and `summary` are read, so a copy of the recording holding just those fields (and the
manifest and splits) is enough. Writes summary_predictor.pth (the best epoch's weights, the
normalization and the training-mean summary used by evaluate.summary=mean) and metrics.json with R^2
(1 - residual / total variance, summed over the 256 dimensions) for the MLP and, as a reference, a
ridge-regression fit.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from dml.data.shards import ShardReader, manifest_digest
from dml.data.splits import load_splits
from dml.paths import dataset_dir
from dml.policies.summary_predictor import SummaryPredictor
from dml.stages._main import Run, main
from dml.stages.train_encoder import save_atomic


def load(recording, split: str):
    r = ShardReader(recording)
    idx = load_splits(recording)[split]
    return r.read("student_obs")[idx].astype(np.float32), r.read("summary")[idx].astype(np.float32)


def r2(pred: np.ndarray, true: np.ndarray, mean: np.ndarray) -> float:
    return float(1.0 - ((pred - true) ** 2).sum() / ((true - mean) ** 2).sum())


def ridge(x: np.ndarray, y: np.ndarray, lam: float = 1e-2):
    xm, xs = x.mean(0), x.std(0) + 1e-5
    z = np.clip((x - xm) / xs, -5, 5)
    z1 = np.concatenate([z, np.ones((len(z), 1), np.float32)], 1).astype(np.float64)
    w = np.linalg.solve(z1.T @ z1 + lam * len(z1) * np.eye(z1.shape[1]), z1.T @ y.astype(np.float64))
    return lambda q: np.concatenate([np.clip((q - xm) / xs, -5, 5), np.ones((len(q), 1), np.float32)], 1) @ w


def fit_summary(run: Run) -> None:
    cfg, f = run.cfg, run.cfg.fit_summary
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    rec = dataset_dir(f.dataset)
    sets = {"train": load(rec, "train"), "val": load(rec, "val")}
    if f.get("heldout_dataset"):
        sets["heldout"] = load(dataset_dir(f.heldout_dataset), "test")
    xtr, ytr = sets["train"]
    model = SummaryPredictor(xtr.shape[1], ytr.shape[1], tuple(f.hidden))
    model.obs_mean.copy_(torch.from_numpy(xtr.mean(0)))
    model.obs_std.copy_(torch.from_numpy(xtr.std(0)).clamp(min=1e-5))
    model.sum_mean.copy_(torch.from_numpy(ytr.mean(0)))
    model.sum_std.copy_(torch.from_numpy(ytr.std(0)).clamp(min=1e-5))
    model.to(device)
    run.write_inputs({"dataset": f.dataset, "manifest_digest": manifest_digest(rec),
                      **({"heldout_dataset": f.heldout_dataset} if f.get("heldout_dataset") else {})})
    run.log(f"summary predictor: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters; "
            + ", ".join(f"{k} {len(v[0])}" for k, v in sets.items()))

    gpu = {k: (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)) for k, (x, y) in sets.items()}
    ymean = ytr.mean(0)

    @torch.no_grad()
    def predict(x: torch.Tensor) -> np.ndarray:
        model.eval()
        out = torch.cat([model(x[i:i + 65536]) for i in range(0, len(x), 65536)]).cpu().numpy()
        model.train()
        return out

    opt = torch.optim.AdamW(model.parameters(), lr=f.lr, weight_decay=f.weight_decay)
    steps_per_epoch = len(xtr) // f.batch_size
    total = steps_per_epoch * f.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    best, best_state, curve = -math.inf, None, []
    x, y = gpu["train"]
    for epoch in range(1, f.epochs + 1):
        perm = torch.randperm(len(x), device=device)
        for i in range(steps_per_epoch):
            b = perm[i * f.batch_size:(i + 1) * f.batch_size]
            target = (y[b] - model.sum_mean) / model.sum_std
            loss = F.mse_loss(model.forward_normalized(x[b]), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        scores = {k: r2(predict(gpu[k][0]), sets[k][1], ymean) for k in sets if k != "train"}
        curve.append({"epoch": epoch, **scores})
        run.log(f"epoch {epoch}/{f.epochs}: " + ", ".join(f"{k} R2 {v:.4f}" for k, v in scores.items()))
        if scores["val"] > best:
            best, best_state = scores["val"], {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    final = {k: r2(predict(gpu[k][0]), sets[k][1], ymean) for k in sets}
    lin = ridge(xtr, ytr)
    linear = {k: r2(lin(sets[k][0]), sets[k][1], ymean) for k in sets}
    run.log("best: " + ", ".join(f"{k} R2 {v:.4f}" for k, v in final.items())
            + "; ridge: " + ", ".join(f"{k} {v:.4f}" for k, v in linear.items()))
    save_atomic({**model.cpu().state(), "r2": final, "ridge_r2": linear, "dataset": f.dataset},
                run.dirs.ckpt_dir / "summary_predictor.pth")
    run.write_metrics({"r2": final, "ridge_r2": linear, "curve": curve}, variant="summary-predictor", split="val")


if __name__ == "__main__":
    main("fit_summary", fit_summary)
