"""CPU smoke runs of the extract and train_encoder stages on synthetic data."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensorboard")

from dml.data.shards import ShardReader, manifest_digest  # noqa: E402
from dml.stages import _main  # noqa: E402

from conftest import make_cache, make_recording  # noqa: E402


class FakeTeacher:
    """Deterministic stand-in: tokens are a fixed function of the image."""

    def __init__(self, grid=16, channels=8):
        self.grid, self.channels = grid, channels

    def __call__(self, images):
        x = images.float().mean(dim=(1, 2, 3))[:, None, None, None]
        tokens = x.expand(-1, self.grid, self.grid, self.channels) + torch.arange(self.channels).float()
        return tokens, tokens[:, 0, 0]

    def describe(self):
        return {"kind": "fake"}


def test_extract_writes_aligned_caches_and_train_stats(workspace, monkeypatch):
    from dml.stages import extract as stage
    rec = make_recording(workspace / "datasets" / "rec", n_env=4, frames=6, shard_size=7)
    monkeypatch.setattr(stage, "load_teacher", lambda kind, model_id, device: FakeTeacher())
    _main.main("extract", stage.extract, argv=[
        "device=cpu", "collect.dataset=rec", "extract.batch_size=5",
        "~teachers", "+teachers={t1: {kind: x, model_id: y}}"])
    cache = ShardReader(workspace / "datasets" / "rec.t1")
    images = ShardReader(rec)
    assert cache.count == images.count and cache.meta["source"]["manifest_digest"] == manifest_digest(rec)
    assert [s["count"] for s in cache.manifest["shards"]] == [s["count"] for s in images.manifest["shards"]]
    expected = images.read("rgb").astype(np.float32).mean(axis=(1, 2, 3))
    assert np.allclose(cache.read("tokens")[:, 3, 5, 0].astype(np.float32), expected, rtol=1e-3)
    train = json.loads((rec / "splits.json").read_text())["train"]
    stats = np.load(workspace / "datasets" / "rec.t1" / "stats.npz")
    assert np.allclose(stats["mean"], expected[train].mean() + np.arange(8), rtol=1e-3)


def test_train_encoder_runs_and_resumes(workspace, tmp_path):
    from dml.stages import train_encoder as stage
    rec = make_recording(workspace / "datasets" / "rec", n_env=8, frames=4, size=224)
    for name, channels in (("a", 16), ("b", 8)):
        make_cache(rec, workspace / "datasets" / f"rec.{name}", channels=channels)
    argv = ["device=cpu", "collect.dataset=rec", "distill.epochs=1", "distill.batch_size=4",
            "distill.num_workers=0", "distill.log_every=1",
            "~teachers", "+teachers={a: {kind: x, model_id: y}, b: {kind: x, model_id: y}}"]
    _main.main("train_encoder", stage.train_encoder, argv=argv)
    ckpt = tmp_path / "ckpt"
    assert {"last.pth", "best.pth", "encoder.pth"} <= {p.name for p in ckpt.iterdir()}
    metrics = json.loads((tmp_path / "out" / "artifacts" / "metrics.json").read_text())
    assert metrics["stage"] == "train_encoder" and metrics["epochs"] == 1
    assert np.isfinite(metrics["val/main"]) and np.isfinite(metrics["test/main"])
    encoder = torch.load(ckpt / "encoder.pth")
    assert encoder["arch"] == "vit_tiny" and "patch_embed.weight" in encoder["state_dict"]
    # promoted as pretrained/<name>/encoder.pth, train_policy loads it (strictly) into an RGB policy
    from omegaconf import OmegaConf
    from dml.stages.train_policy import build_policy, init_encoder
    (workspace / "pretrained" / "enc-x").mkdir(parents=True)
    torch.save(encoder, workspace / "pretrained" / "enc-x" / "encoder.pth")
    p = OmegaConf.merge(OmegaConf.load(Path(stage.__file__).parents[1] / "cfg" / "config.yaml").policy,
                        {"encoder": "enc-x"})
    policy = build_policy(p, 340, 22)
    init_encoder(policy, p, type("R", (), {"log": lambda self, m: None})())
    assert torch.equal(policy.encoder.state_dict()["patch_embed.weight"], encoder["state_dict"]["patch_embed.weight"])

    _main.main("train_encoder", stage.train_encoder, argv=argv[:2] + ["distill.epochs=2"] + argv[3:])
    resumed = json.loads((tmp_path / "out" / "artifacts" / "metrics.json").read_text())
    assert resumed["epochs"] == 2 and resumed["steps"] == 2 * metrics["steps"]
