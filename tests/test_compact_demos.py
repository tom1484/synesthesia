"""The compact demonstration format (distillation/.../distill/compact_demos.py): round trips for every kind
of transition upstream records, exact padding points, both precisions, and upstream's tuple files."""
import pytest
import torch

from distillation.rl_pytorch.rl_pytorch.distill import compact_demos as cd


def synthetic(n=12, seed=0):
    """Transitions like distill_collect's: standard, no contact (touch = camera point 0), all-zero first
    steps, one with odd types, and FPS padding points at -palm_center_offset."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, 340, generator=g)
    actions = torch.randn(n, 22, generator=g)
    sigmas = torch.rand(n, 22, generator=g)
    xyz = (torch.rand(n, 808, 3, generator=g) - 0.5) * 0.48
    pc = torch.cat([xyz, cd._types(808, False).expand(n, 808, 3)], dim=-1).clone()
    pc[1, 680:] = pc[1, 0]                       # no contact
    pc[2, 680:] = pc[2, 0]
    pc[3] = 0                                    # first step
    obs[3] = 0
    pc[4, 500:512, :3] = cd.PADDING[0]           # FPS padding (axis offset)
    pc[5, 10, :3] = cd.PADDING[1]                # Baoding offset
    pc[6, 7, 3:] = torch.tensor([1.0, 0, 0])     # a type no rule explains
    return obs, actions, sigmas, pc


def test_round_trip_lossless_f32():
    data = synthetic()
    packed = cd.pack(*data, xyz_dtype=torch.float32)
    assert packed["kind"].tolist()[:7] == [cd.KIND_STANDARD, cd.KIND_TOUCH_FROM_CAMERA, cd.KIND_TOUCH_FROM_CAMERA,
                                           cd.KIND_ZERO, cd.KIND_STANDARD, cd.KIND_STANDARD, cd.KIND_RAW]
    out = cd.unpack(packed)
    for a, b in zip(out, data):
        assert torch.equal(a, b)
    cd.check(data, packed, xyz_tol=0.0)


def test_f16_keeps_types_padding_and_small_error():
    data = synthetic()
    packed = cd.pack(*data, xyz_dtype=torch.float16)
    obs, actions, sigmas, pc = cd.unpack(packed)
    assert torch.equal(obs, data[0]) and torch.equal(actions, data[1]) and torch.equal(sigmas, data[2])
    assert torch.equal(pc[..., 3:], data[3][..., 3:])
    assert (pc[..., :3] - data[3][..., :3]).abs().max() <= 1.3e-4  # |x| <= 0.24: half-ulp of float16
    assert torch.equal(pc[4, 500:512, :3], cd.PADDING[0].expand(12, 3))  # bit for bit
    assert torch.equal(pc[5, 10, :3], cd.PADDING[1])
    assert torch.equal(pc[6], data[3][6])  # raw transition kept whole
    cd.check(data, packed, xyz_tol=1e-3)


def test_check_catches_corruption():
    data = synthetic()
    packed = cd.pack(*data, xyz_dtype=torch.float32)
    packed["kind"][1] = cd.KIND_STANDARD
    with pytest.raises(AssertionError):
        cd.check(data, packed, xyz_tol=0.0)


def test_size_per_transition():
    n = 64
    obs, actions, sigmas, pc = synthetic(n)
    size = lambda d: sum(v.numel() * v.element_size() for v in d.values() if torch.is_tensor(v)) / n
    upstream = sum(t.numel() * 4 for t in (obs, actions, sigmas, pc)) / n
    f32 = size(cd.pack(obs, actions, sigmas, pc, torch.float32))
    f16 = size(cd.pack(obs, actions, sigmas, pc, torch.float16))
    assert upstream == 20928  # 1360 + 88 + 88 + 19392
    # 11.2 and 6.4 KB, plus ~0.3 KB here for the one raw transition in 64
    assert f32 < 0.56 * upstream and f16 < 0.33 * upstream, (f32, f16)


@pytest.mark.parametrize("fmt", ["", "compact-f32", "compact-f16"])
def test_save_and_load_files(tmp_path, monkeypatch, fmt):
    data = synthetic()
    path = str(tmp_path / "teacher_batch_0_0.pt")
    monkeypatch.setenv(cd.ENV_VAR, fmt)
    cd.save_demos(path, *data)
    assert [p.name for p in tmp_path.iterdir()] == ["teacher_batch_0_0.pt"]  # no .tmp left behind
    raw = torch.load(path)
    assert isinstance(raw, tuple) if not fmt else raw["format"] == cd.FORMAT
    out = cd.load_demos(path)
    assert torch.equal(out[3][..., 3:], data[3][..., 3:])
    assert (out[3][..., :3] - data[3][..., :3]).abs().max() <= (0 if fmt != "compact-f16" else 1.3e-4)
    no_pc = cd.load_demos(path, pointcloud=False)  # the no-pc ablation: same obs, actions, sigmas; no cloud
    assert no_pc[3] is None and all(torch.equal(a, b) for a, b in zip(no_pc[:3], out[:3]))


def test_unknown_format_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(cd.ENV_VAR, "zip")
    with pytest.raises(ValueError):
        cd.save_demos(str(tmp_path / "x.pt"), *synthetic())


def upstream_padding_loop(pc):
    """distill_bc_warmup.py's loop as released (CPU instead of .cuda())."""
    for i in range(pc.shape[0]):
        zeros = torch.where(pc[i, :, :3] == -torch.tensor([5.7225e-01, 1.0681e-04, 1.7850e-01]))
        pc[i][zeros[0]] = pc[i, 0, :].clone()
        zeros2 = torch.where(pc[i, :, :3] == -torch.tensor([5.3432e-01, -1.5243e-06, 2.0256e-01]))
        pc[i][zeros2[0]] = pc[i, 0, :].clone()
    return pc


def test_replace_padding_matches_upstream_loop():
    pc = synthetic(32, seed=3)[3]
    pc[7, 3, 0] = cd.PADDING[0, 0]           # one coordinate only: upstream still replaces the point
    pc[8, 9, 1] = cd.PADDING[1, 1]
    pc[9, 0, :3] = cd.PADDING[0]             # point 0 itself is padding
    pc[9, 20:30, :3] = cd.PADDING[0]
    pc[10, 0, 2] = cd.PADDING[1, 2]          # point 0 matches the second offset only
    pc[10, 40:44, :3] = cd.PADDING[1]
    want = upstream_padding_loop(pc.clone())
    got = cd.replace_padding(pc.clone())
    assert torch.equal(got, want)
    assert not torch.equal(want, pc)          # the case actually exercises replacements


def test_f16_keeps_per_coordinate_padding_matches():
    data = synthetic()
    data[3][0, 33, 1] = cd.PADDING[0, 1]      # a lone matching coordinate
    packed = cd.pack(*data, xyz_dtype=torch.float16)
    out = cd.unpack(packed)[3]
    assert torch.equal(out[0, 33, :3], data[3][0, 33, :3])
    assert torch.equal(cd.replace_padding(out.clone())[..., 3:], upstream_padding_loop(data[3].clone())[..., 3:])
    ours, theirs = cd.replace_padding(out.clone()), upstream_padding_loop(data[3].clone())
    assert torch.equal(ours[0, 33], ours[0, 0]) and torch.equal(theirs[0, 33], theirs[0, 0])  # replaced in both
    assert (ours[..., :3] - theirs[..., :3]).abs().max() <= 1.3e-4  # only float16 rounding remains
    cd.check(data, packed, xyz_tol=1e-3)
