# dml: a compact file format for upstream's demonstration files (teacher_batch_<worker>_<k>.pt), written by
# distill_collect.py when DML_DEMO_FORMAT is set and read by distill_bc_warmup.py whatever the format
# (load_demos recognizes both). knowledge/decisions/0016.
#
# Upstream stores (obs, actions, sigmas, pointcloud) as float32: 20.9 KB per transition, 19.4 KB of it the
# (808, 6) point cloud. Its last 3 channels are a point type that follows from the point's index:
#   camera points 0-511 [0,1,0]; robot points 512-679 [1,0,0]; touch points 680-807 [0,0,1], except
#   with no contact, when vec_task copies camera point 0 (type included) into all 128 touch points;
#   and the first step of each env records an all-zero cloud (and observation).
# So the types become one code per transition (KIND_*), checked on write; a transition matching no code
# keeps its full float32 cloud. xyz is stored as float32 (DML_DEMO_FORMAT=compact-f32, lossless) or
# float16 (compact-f16: within ±0.24 m of the palm the error is at most 0.06 mm). Any point with a
# coordinate exactly equal to the same coordinate of -palm_center_offset is kept exact: BC
# (replace_padding) replaces such points, matching per coordinate, as upstream's loop did. No offset
# coordinate is representable in float16, so a decoded coordinate never matches by accident.
# obs, actions and sigmas stay float32.
import os
from typing import Dict, Tuple

import torch

FORMAT = "dml-compact-demos-v1"
ENV_VAR = "DML_DEMO_FORMAT"
XYZ_DTYPES = {"compact-f32": torch.float32, "compact-f16": torch.float16}
CAMERA, ROBOT, TOUCH = 512, 168, 128  # multi-modality-plus layout
KIND_STANDARD, KIND_TOUCH_FROM_CAMERA, KIND_ZERO, KIND_RAW = 0, 1, 2, 3
# palm_center_offset in vec_task.fetch_camera_observations (axis tasks, then Baoding)
PADDING = torch.tensor([[-5.7225e-01, -1.0681e-04, -1.7850e-01],
                        [-5.3432e-01, 1.5243e-06, -2.0256e-01]], dtype=torch.float32)


def _types(n_points: int, touch_from_camera: bool) -> torch.Tensor:
    t = torch.zeros(n_points, 3)
    t[:CAMERA, 1] = 1
    t[CAMERA:CAMERA + ROBOT, 0] = 1
    t[CAMERA + ROBOT:, 1 if touch_from_camera else 2] = 1
    return t


def pack(obs, actions, sigmas, pointcloud, xyz_dtype=torch.float16) -> Dict:
    """The compact dict for one file; pointcloud (N, 808, 6) float32."""
    pc = pointcloud.detach().to("cpu", torch.float32)
    n, p, _ = pc.shape
    assert p == CAMERA + ROBOT + TOUCH, pc.shape
    xyz, typ = pc[..., :3], pc[..., 3:]
    standard = (typ == _types(p, False)).all(-1).all(-1)
    from_camera = (typ == _types(p, True)).all(-1).all(-1)
    zero = (pc == 0).all(-1).all(-1)
    kind = torch.full((n,), KIND_RAW, dtype=torch.uint8)
    kind[standard] = KIND_STANDARD
    kind[from_camera] = KIND_TOUCH_FROM_CAMERA
    kind[zero] = KIND_ZERO
    raw_idx = (kind == KIND_RAW).nonzero().flatten()
    # points that must come back bit for bit: any coordinate equal to the padding's (BC matches per coordinate)
    exact = torch.zeros(n, p, dtype=torch.bool)
    for pad in PADDING:
        exact |= (xyz == pad).any(-1)
    exact_idx = exact.nonzero()  # (K, 2)
    out = {
        "format": FORMAT,
        "obs": obs.detach().to("cpu", torch.float32),
        "actions": actions.detach().to("cpu", torch.float32),
        "sigmas": sigmas.detach().to("cpu", torch.float32),
        "xyz": xyz.to(xyz_dtype).contiguous(),
        "kind": kind,
        "exact_idx": exact_idx,
        "exact_xyz": xyz[exact_idx[:, 0], exact_idx[:, 1]].clone(),
        "raw_idx": raw_idx,
        "raw_pointcloud": pc[raw_idx].clone(),
    }
    return out


def unpack(d: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(obs, actions, sigmas, pointcloud float32 (N, 808, 6)), as upstream's files hold them."""
    assert d.get("format") == FORMAT, d.get("format")
    xyz = d["xyz"].to(torch.float32)
    n, p, _ = xyz.shape
    kind = d["kind"]
    typ = torch.empty(n, p, 3)
    typ[:] = _types(p, False)
    typ[kind == KIND_TOUCH_FROM_CAMERA] = _types(p, True)
    typ[kind == KIND_ZERO] = 0
    xyz[kind == KIND_ZERO] = 0
    idx = d["exact_idx"]
    if len(idx):
        xyz[idx[:, 0], idx[:, 1]] = d["exact_xyz"]
    pc = torch.cat([xyz, typ], dim=-1)
    if len(d["raw_idx"]):
        pc[d["raw_idx"]] = d["raw_pointcloud"]
    return d["obs"], d["actions"], d["sigmas"], pc


def check(original, packed: Dict, xyz_tol: float) -> None:
    """Raise unless unpack(packed) gives back `original` (types, obs, actions, sigmas exactly; xyz within
    xyz_tol; exact points and raw transitions bit for bit)."""
    obs, actions, sigmas, pc = (t.detach().to("cpu", torch.float32) for t in original)
    o, a, s, q = unpack(packed)
    assert torch.equal(o, obs) and torch.equal(a, actions) and torch.equal(s, sigmas), "obs/actions/sigmas changed"
    assert torch.equal(q[..., 3:], pc[..., 3:]), "point types changed"
    err = (q[..., :3] - pc[..., :3]).abs().max().item() if len(pc) else 0.0
    assert err <= xyz_tol, f"xyz error {err} > {xyz_tol}"
    idx = packed["exact_idx"]
    assert torch.equal(q[idx[:, 0], idx[:, 1]], pc[idx[:, 0], idx[:, 1]]), "padding points not exact"
    for pad in PADDING:  # BC's per-coordinate padding test sees the same points
        assert torch.equal(q[..., :3] == pad, pc[..., :3] == pad), "padding points moved"


def save_demos(path: str, obs, actions, sigmas, pointcloud) -> None:
    """torch.save in upstream's tuple form, or the compact form when DML_DEMO_FORMAT names one; the compact
    file is checked against the original before it is written."""
    fmt = os.environ.get(ENV_VAR, "")
    if not fmt:
        torch.save((obs, actions, sigmas, pointcloud), path)
        return
    if fmt not in XYZ_DTYPES:
        raise ValueError(f"{ENV_VAR}={fmt}: expected one of {sorted(XYZ_DTYPES)} or unset")
    packed = pack(obs, actions, sigmas, pointcloud, XYZ_DTYPES[fmt])
    check((obs, actions, sigmas, pointcloud), packed, xyz_tol=0.0 if fmt == "compact-f32" else 1e-3)
    tmp = path + ".tmp"
    torch.save(packed, tmp)
    os.replace(tmp, path)  # never a half-written file under the name BC lists


def replace_padding(pc: torch.Tensor) -> torch.Tensor:
    """distill_bc_warmup's padded-point replacement for a (B, 808, 6) batch, without its per-sample loop:
    for each offset in turn, every point with any coordinate equal to that offset's coordinate becomes
    the sample's point 0 (as it was before that pass). In place, and returned."""
    for pad in PADDING.to(pc.device):
        hit = (pc[:, :, :3] == pad).any(-1, keepdim=True)  # (B, P, 1)
        pc.copy_(torch.where(hit, pc[:, :1].clone(), pc))
    return pc


def load_demos(path: str, map_location=None, pointcloud: bool = True):
    """(obs, actions, sigmas, pointcloud) from either format. pointcloud=False skips rebuilding the cloud
    (None in its place): the no-pc ablation never reads it, and rebuilding is most of the load time."""
    d = torch.load(path, map_location=map_location)
    if isinstance(d, dict) and d.get("format") == FORMAT:
        if not pointcloud:
            return d["obs"], d["actions"], d["sigmas"], None
        return unpack(d)
    return d if pointcloud else (*d[:3], None)
