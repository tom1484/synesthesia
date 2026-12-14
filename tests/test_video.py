"""Demo-video frames (dml/video.py) on the CPU."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dml.video import FrameRecorder  # noqa: E402


def test_frames_are_cut_at_each_episode_end_and_indexed(tmp_path):
    rec = FrameRecorder(2)
    for t in range(5):  # 3 envs; only the first 2 are kept
        rgb = torch.full((3, 4, 6, 3), t, dtype=torch.uint8)
        rgb[1] += 100
        rec.record(rgb, torch.tensor([0.1 * t, 0.2 * t, 9.0]))
    episodes = [{"env": 0, "object": "a", "steps": 5}, {"env": 1, "object": "b", "steps": 3},
                {"env": 2, "object": "c", "steps": 5}]
    index = rec.save(tmp_path, episodes)
    assert [e["file"] for e in index] == ["env000.npz", "env001.npz"]
    a, b = np.load(tmp_path / "env000.npz"), np.load(tmp_path / "env001.npz")
    assert a["frames"].shape == (5, 4, 6, 3) and a["frames"].dtype == np.uint8
    assert b["frames"].shape == (3, 4, 6, 3) and b["frames"][2, 0, 0, 0] == 102
    np.testing.assert_allclose(b["turns"], [0.0, 0.2, 0.4], atol=1e-6)
    saved = json.loads((tmp_path / "index.json").read_text())
    assert saved["step_seconds"] == 0.1 and saved["envs"][1]["object"] == "b"


def test_recording_needs_an_image():
    with pytest.raises(RuntimeError, match="rgb driver"):
        FrameRecorder(1).record(None, torch.zeros(1))


def test_pick_and_grid_on_synthetic_frames(tmp_path):
    pytest.importorskip("PIL")
    from dml.report import demo_video
    rec = FrameRecorder(4)
    n = 40
    for t in range(n):
        rec.record(torch.randint(0, 255, (4, 16, 16, 3), dtype=torch.uint8),
                   torch.tensor([0.0, 0.05 * t, 0.1 * max(0, t - 20), 0.01 * t]))
    names = list(demo_video.SHAPE_NAMES)
    rec.save(tmp_path, [{"env": i, "object": names[i], "steps": n, "rotation_turns": 1.0, "causes": []}
                        for i in range(4)])
    rows = {r["env"]: r for r in demo_video.pick(tmp_path, seconds=1.0)}  # 10-step windows
    assert rows[2]["window_start"] >= 20 and rows[2]["window_turns"] == pytest.approx(1.0, abs=1e-5)
    assert rows[1]["shape"] == "Thin block"
    tiles = [demo_video.tile_frames(tmp_path, env, 5, 10, scale=2) for env in range(4)]
    assert tiles[1][1][0] == 0.0 and tiles[1][1][-1] == pytest.approx(0.45, abs=1e-5)
    frames = demo_video.compose(tiles, gap=4)
    assert len(frames) == 10 and frames[0].size == (2 * 32 + 4, 2 * 32 + 4)
    # A still has the shape name but no counter: the bottom-left corner stays the camera image.
    out = tmp_path / "still.png"
    demo_video.main(["grid-still", str(tmp_path), str(out), "--tiles", "0:5", "1:5", "--scale", "4", "--gap", "4"])
    from PIL import Image
    still, image = np.asarray(Image.open(out)), tiles_image(tmp_path, 0, 5, 4)
    assert still.shape == (64, 2 * 64 + 4, 3)
    np.testing.assert_array_equal(still[-12:, :12], image[-12:, :12])
    assert not np.array_equal(still[:12, :12], image[:12, :12])


def tiles_image(video_dir, env, step, scale):
    from dml.report import demo_video
    return np.asarray(demo_video.tile_frames(video_dir, env, step, 1, scale)[0][0].convert("RGB"))
