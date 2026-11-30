"""dml.noise on the CPU: each kind's effect, levels, per-episode persistence, and the shared view."""
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from dml.noise import PerceptionNoise, gaussian_blur

CFG = OmegaConf.load(Path(__file__).resolve().parents[1] / "dml/cfg/config.yaml").noise


def make(kind, level=1, n=64):
    cfg = OmegaConf.merge(CFG, {"kind": kind, "level": level})
    return PerceptionNoise(cfg, n, "cpu", seed=0)


def depth_images(n=64, h=72, w=96, z=0.5):
    return torch.full((n, h, w), -z)


def rgb_images(n=64, h=224, w=224, value=128):
    return torch.full((n, h, w, 3), value, dtype=torch.uint8)


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_dropout_fraction_matches_on_both_sensors(level):
    p = CFG.dropout_p[level]
    noise = make("dropout", level)
    d = noise.depth(depth_images())
    r = noise.rgb(rgb_images())
    assert abs(d.isnan().float().mean().item() - p) < 0.01
    assert abs((r.sum(-1) == 0).float().mean().item() - p) < 0.01


@pytest.mark.parametrize("level", [0, 1, 2])
def test_occlusion_covers_the_area_of_the_depth_view(level):
    a = CFG.occlude_area[level]
    noise = make("occlude", level, n=256)
    d = noise.depth(depth_images(256))
    assert abs(d.isnan().float().mean().item() - a) < 0.02
    r = noise.rgb(rgb_images(256))
    lost = r.sum(-1) == 0
    band = (224 - 168) // 2  # the square image's rows outside the 4:3 depth view
    assert not lost[:, :band].any() and not lost[:, -band:].any()
    assert abs(lost[:, band:-band].float().mean().item() - a) < 0.02


@pytest.mark.parametrize("level", [0, 1, 2])
def test_blobs_cover_the_area_in_clusters_on_both_sensors(level):
    a = CFG.blob_area[level]
    noise = make("blobs", level, n=128)
    lost = noise.depth(depth_images(128)).isnan()
    assert abs(lost.float().mean().item() - a) < 0.04
    # clustered: a lost pixel's right-hand neighbor is far more often lost than chance
    both = (lost[:, :, :-1] & lost[:, :, 1:]).float().mean() / lost[:, :, :-1].float().mean()
    assert both > max(0.6, a + 0.3)  # chance would be about a; a disc ~3 px across gives ~0.8
    r = noise.rgb(rgb_images(128)).sum(-1) == 0
    band = (224 - 168) // 2
    assert not r[:, :band].any() and not r[:, -band:].any()
    assert abs(r[:, band:-band].float().mean().item() - a) < 0.04
    assert not torch.equal(noise.depth(depth_images(128)).isnan(), lost)  # fresh every frame


def test_occlusion_holds_for_an_episode_and_changes_on_reset():
    noise = make("occlude", 1, n=8)
    progress = torch.zeros(8, dtype=torch.long)
    first = noise.depth(depth_images(8), progress).isnan()
    same = noise.depth(depth_images(8), progress + 1).isnan()
    assert torch.equal(first, same)
    restarted = progress + 2
    restarted[0] = 0  # env 0 starts a new episode
    after = noise.depth(depth_images(8), restarted).isnan()
    assert not torch.equal(after[0], first[0])
    assert torch.equal(after[1:], first[1:])


def test_depth_sensor_error_grows_with_distance_and_keeps_missing_pixels():
    noise = make("depth_sensor", 2)
    near = -noise.depth(depth_images(z=0.25))
    far = -noise.depth(depth_images(z=1.0))
    assert (far - 1.0).std() > 8 * (near - 0.25).std()
    d = depth_images()
    d[:, :10] = 0.0
    assert (noise.depth(d)[:, :10] == 0).all()
    assert make("depth_sensor").rgb(rgb_images()).equal(rgb_images())


def test_depth_sensor_drops_edge_pixels():
    d = depth_images(z=0.5)
    d[:, :, 48:] = -0.8  # a 30 cm step
    out = make("depth_sensor", 2).depth(d)  # edge_drop_p 1.0 at level 2
    assert out[:, :, 47:49].isnan().all()
    assert not out[:, :, :40].isnan().any()


def test_rgb_sensor_changes_only_rgb_and_is_bounded():
    noise = make("rgb_sensor", 1)
    r = noise.rgb(rgb_images())
    assert r.dtype == torch.uint8 and not r.equal(rgb_images())
    assert noise.depth(depth_images()).equal(depth_images())


def test_blur_keeps_constant_images():
    x = torch.full((2, 20, 20, 3), 100.0)
    assert torch.allclose(gaussian_blur(x, 1.5), x)


def test_none_is_identity_and_levels_are_checked():
    assert make("none").rgb(rgb_images()).equal(rgb_images())
    with pytest.raises(ValueError):
        make("dropout", level=5).depth(depth_images())
    with pytest.raises(ValueError):
        make("fog")


@pytest.mark.parametrize("kind", ["dropout", "blobs", "occlude", "depth_sensor"])
def test_lost_depth_points_fail_any_crop_box(kind):
    """Lost pixels must not land anywhere: 0 put them at the camera, inside upstream's crop box."""
    d = depth_images()
    d[:, 30:40, 40:60] = -0.3  # an object in front: gives depth edges
    out = make(kind, 2).depth(d)
    lost = out.isnan()
    assert lost.any() and not (out == 0).any()
    pc = torch.randn(64, 72, 96, 3) * -out.unsqueeze(-1)  # as upstream: norm_pc * -depth
    inside = (pc > -1e9) & (pc < 1e9)  # any finite box
    assert not inside.all(-1)[lost].any()


def test_depth_sensor_keeps_no_return_pixels():
    d = depth_images()
    d[:, :5] = -float("inf")
    out = make("depth_sensor", 2).depth(d)
    assert torch.isinf(out[:, :5]).all()


def test_first_rectangles_are_kept_for_occlusion_logging():
    noise = make("occlude", 1, n=8)
    progress = torch.zeros(8, dtype=torch.long)
    d = noise.depth(depth_images(8), progress)
    first = noise.first_rects["depth"].clone()
    assert torch.equal(noise.rect_mask(first, 72, 96), d.isnan())
    restarted = progress + 2
    restarted[0] = 0
    noise.depth(depth_images(8), restarted)  # env 0 draws a new rectangle
    assert torch.equal(noise.first_rects["depth"], first)


def test_blind_removes_every_camera_input():
    noise = make("blind", 0)
    assert noise.depth(depth_images()).isnan().all()
    assert (noise.rgb(rgb_images()) == 0).all()


def test_object_hidden_removes_object_points_and_blacks_the_same_pixels():
    noise = make("object_hidden", 0, n=2)
    pc = torch.zeros(2, 72, 96, 3)
    pc[..., 0] = 0.7  # inside an x 0.5-10, y -1-1, z 0.12-0.8 box
    pc[..., 2] = 0.3
    pc[:, :, :10, 2] = 0.0  # out of the box (below)
    seg = torch.full((2, 72, 96), 2, dtype=torch.int32)
    seg[:, 30:40, 40:60] = 0  # the object
    seg[:, :, :10] = 0  # background, out of the box
    out = noise.points(pc, seg, torch.tensor([0.5, 10, -1, 1, 0.12, 0.8]))
    lost = out.isnan().any(-1)
    assert lost[:, 30:40, 40:60].all() and lost.sum() == 2 * 10 * 20
    assert noise.depth(depth_images(2)).equal(depth_images(2))
    r = noise.rgb(rgb_images(2)).sum(-1) == 0
    band = (224 - 168) // 2
    assert r[:, band + 71:band + 93, 94:140].all() and r.float().mean() < 0.05  # depth px 40 -> 93.3
    assert make("dropout", 0, n=2).points(pc, seg, torch.zeros(6)).equal(pc)


@pytest.mark.parametrize("kind,level", [("dropout", 1), ("blobs", 1)])
def test_persistent_masks_hold_for_an_episode_and_change_on_reset(kind, level):
    cfg = OmegaConf.merge(CFG, {"kind": kind, "level": level, "persistent": True})
    noise = PerceptionNoise(cfg, 8, "cpu", seed=0)
    progress = torch.zeros(8, dtype=torch.long)
    first_d = noise.depth(depth_images(8), progress).isnan()
    first_r = noise.rgb(rgb_images(8), progress).sum(-1) == 0
    assert torch.equal(noise.depth(depth_images(8), progress + 1).isnan(), first_d)
    assert torch.equal(noise.rgb(rgb_images(8), progress + 1).sum(-1) == 0, first_r)
    restarted = progress + 2
    restarted[0] = 0  # env 0 starts a new episode
    after_d = noise.depth(depth_images(8), restarted).isnan()
    after_r = noise.rgb(rgb_images(8), restarted).sum(-1) == 0
    assert not torch.equal(after_d[0], first_d[0]) and torch.equal(after_d[1:], first_d[1:])
    assert not torch.equal(after_r[0], first_r[0]) and torch.equal(after_r[1:], first_r[1:])
    # same coverage as the per-frame masks
    target = CFG.dropout_p[level] if kind == "dropout" else CFG.blob_area[level]
    assert abs(first_d.float().mean().item() - target) < 0.06


def test_persistent_is_only_for_dropout_and_blobs():
    with pytest.raises(ValueError):
        PerceptionNoise(OmegaConf.merge(CFG, {"kind": "depth_sensor", "persistent": True}), 4, "cpu")
