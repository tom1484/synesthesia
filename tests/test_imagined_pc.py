"""The batched imagined point cloud (isaacgymenvs/utils/imagined_pc.py) against upstream's per-env
fetch_imagined_pointcloud (tasks/base/vec_task.py): transforms, area weighting, touch-point layout and,
where Open3D is installed, the point distribution on the real link meshes."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from isaacgymenvs.utils.imagined_pc import (CONTACT_BOX, TIP_CENTER, TIP_R0, TOUCH_POINTS, ImaginedPointCloud,
                                            open3d_triangles, quat_xyzw_to_matrix)

ROOT = Path(__file__).resolve().parents[1]
MESHES = ROOT / "assets/urdf/allegro_hand_description/meshes"


def random_quat(n, gen):
    q = torch.randn(n, 4, generator=gen)
    return q / q.norm(dim=-1, keepdim=True)


def states(bodies, n, gen):
    """(n, bodies, 13) rigid-body states with random positions and orientations."""
    s = torch.zeros(n, bodies, 13)
    s[..., :3] = torch.randn(n, bodies, 3, generator=gen) * 0.1
    s[..., 3:7] = random_quat(n * bodies, gen).reshape(n, bodies, 4)
    return s


def tiny_mesh(p, eps=1e-7):
    """A triangle of size eps at p: every sample is p to within eps."""
    v = np.array([p, p + [eps, 0, 0], p + [0, eps, 0]], dtype=np.float64)
    return v, np.array([[0, 1, 2]])


def test_quaternion_matrix():
    q = torch.tensor([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])  # 90 deg about z
    assert torch.allclose(quat_xyzw_to_matrix(q), torch.tensor(TIP_R0, dtype=torch.float32), atol=1e-6)
    r = quat_xyzw_to_matrix(random_quat(50, torch.Generator().manual_seed(0)))
    assert torch.allclose(r @ r.transpose(-1, -2), torch.eye(3).expand(50, 3, 3), atol=1e-5)
    assert torch.allclose(torch.det(r), torch.ones(50), atol=1e-5)


def test_link_and_tip_transforms_follow_upstream():
    gen = torch.Generator().manual_seed(1)
    p_link, p_tip = np.array([0.01, -0.02, 0.03]), np.array([5.0, 7.0, 30.0])  # tips are in mm
    pc = ImaginedPointCloud([(2, "link_1.0", *tiny_mesh(p_link)), (0, "link_3.0_tip", *tiny_mesh(p_tip))], [])
    s = states(3, 16, gen)
    pts = pc.robot_points(s).reshape(16, 2, 8, 3)
    r = quat_xyzw_to_matrix(s[..., 3:7]).double().numpy()
    pos = s[..., :3].double().numpy()
    for i in range(16):
        # upstream: mesh.rotate(rot1, center=0); mesh.translate(pos)
        want_link = r[i, 2] @ p_link + pos[i, 2]
        # upstream: scale 0.001 about 0, rotate R0 then R1 about c, translate pos - c
        want_tip = r[i, 0] @ TIP_R0 @ (0.001 * p_tip - TIP_CENTER) + pos[i, 0]
        assert np.allclose(pts[i, 0].numpy(), want_link, atol=1e-5)
        assert np.allclose(pts[i, 1].numpy(), want_tip, atol=1e-5)


def test_points_take_open3d_fixed_triangles_and_are_uniform_inside():
    """Open3D gives point k to the first triangle whose cumulative area fraction F has round(8F) > k:
    areas 0.5 and 1.5 (F = 0.25, 1) put points 0-1 in the first triangle and 2-7 in the second."""
    torch.manual_seed(0)
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],          # area 0.5
                  [0, 0, 1], [3, 0, 1], [0, 1, 1]], float)  # area 1.5
    pc = ImaginedPointCloud([(0, "link_0.0", v, np.array([[0, 1, 2], [3, 4, 5]]))], [])
    s = torch.zeros(4000, 1, 13)
    s[..., 6] = 1  # identity
    pts = pc.robot_points(s)  # (4000, 8, 3)
    assert (pts[:, :2, 2].abs() < 1e-6).all() and ((pts[:, 2:, 2] - 1).abs() < 1e-6).all()
    # uniform inside a triangle: the mean is its centroid
    assert torch.allclose(pts[:, :2].reshape(-1, 3).mean(0), torch.tensor([1 / 3, 1 / 3, 0.0]), atol=0.01)
    assert torch.allclose(pts[:, 2:].reshape(-1, 3).mean(0), torch.tensor([1.0, 1 / 3, 1.0]), atol=0.025)  # x std 0.7: ~5 SE


def test_open3d_rounding_is_half_away_from_zero():
    # areas 2.5 and 5.5 (of 8): round(8 x 0.3125) = round(2.5) = 3 in C++, not numpy's 2
    c = np.array([[[0, 0, 0], [5, 0, 0], [0, 1, 0]],
                  [[0, 0, 1], [11, 0, 1], [0, 1, 1]]], float)
    assert open3d_triangles(c).tolist() == [0, 0, 0, 1, 1, 1, 1, 1]


def test_touch_points_order_padding_and_box():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(2)
    # rigid-body-dict order: body 5 (slot 2), body 6 (slot 0), body 7 (slot 1)
    pc = ImaginedPointCloud([(0, "link_0.0", *tiny_mesh(np.zeros(3)))], [(5, 2), (6, 0), (7, 1)])
    s = states(8, 3, gen)
    contacts = torch.zeros(3, 16)
    contacts[0, [0, 2]] = 1.0      # slots 0 and 2: bodies 6 and 5, emitted as 5 then 6
    contacts[2, [0, 1, 2]] = 0.3   # all three
    _, touch = pc(s, contacts)
    assert touch.shape == (3, TOUCH_POINTS, 6)
    assert torch.equal(touch[..., 3:], torch.tensor([0.0, 0, 1]).expand(3, TOUCH_POINTS, 3))
    xyz = touch[..., :3]

    def local(env, body, p):
        r = quat_xyzw_to_matrix(s[env, body, 3:7])
        return (p - s[env, body, :3]) @ r  # r^T (p - pos)

    half = torch.tensor(CONTACT_BOX) / 2 + 1e-6
    assert (local(0, 5, xyz[0, 0:8]).abs() <= half).all()
    assert (local(0, 6, xyz[0, 8:16]).abs() <= half).all()
    assert torch.equal(xyz[0, 16:], xyz[0, :1].expand(TOUCH_POINTS - 16, 3))
    assert torch.equal(xyz[1], torch.zeros(TOUCH_POINTS, 3))  # no contact: zeros
    for j, body in enumerate([5, 6, 7]):
        assert (local(2, body, xyz[2, 8 * j:8 * j + 8]).abs() <= half).all()
    assert torch.equal(xyz[2, 24:], xyz[2, :1].expand(TOUCH_POINTS - 24, 3))
    # the box is filled: spread close to the uniform's (width / sqrt(12)) over many draws
    s2 = states(8, 2000, gen)
    many = pc.touch_points(s2, torch.ones(2000, 16))
    r5 = quat_xyzw_to_matrix(s2[:, 5, 3:7])  # all triggered: body 5's points come first
    loc = torch.einsum("nki,nij->nkj", many[:, 0:8] - s2[:, 5:6, :3], r5).reshape(-1, 3)
    assert torch.allclose(loc.std(0), torch.tensor(CONTACT_BOX) / math.sqrt(12), rtol=0.05)


def test_link_lists_follow_upstream_loop_order():
    meshes = {n: tiny_mesh(np.zeros(3)) for n in ["base_link", "link_0.0", "link_3.0_tip"]}
    rb_dict = {"world": 0, "palm_link": 1, "base_link": 2, "link_0.0_fsr": 3, "link_0.0": 4,
               "link_x": 5, "link_3.0_tip": 6, "link_3.0_tip_fsr": 7}
    pc = ImaginedPointCloud.from_rigid_bodies(rb_dict, meshes, ["link_3.0_tip_fsr", "link_0.0_fsr"])
    assert pc.mesh_body.tolist() == [2, 4, 6]
    assert pc.sensor_body.tolist() == [3, 7] and pc.sensor_slot.tolist() == [1, 0]
    robot, touch = pc(torch.zeros(4, 8, 13), torch.zeros(4, 16))
    assert robot.shape == (4, 24, 6) and touch.shape == (4, TOUCH_POINTS, 6)
    assert robot.dtype == torch.float32 and torch.equal(robot[..., 3:], torch.tensor([1.0, 0, 0]).expand(4, 24, 3))


@pytest.mark.parametrize("name,stl", [("link_3.0_tip", "modified_tip.STL"), ("link_1.0", "link_1.0.STL"),
                                      ("link_12.0", "link_12.0_right.STL")])
def test_matches_open3d_on_real_meshes(name, stl):
    """Upstream's per-env steps (deepcopy, scale/rotate/translate, sample_points_uniformly with 8
    points) against the batched sampler on one pose: each of the 8 points falls in the same triangle,
    and its mean and spread agree."""
    o3d = pytest.importorskip("open3d", exc_type=ImportError)  # some wheels need system libraries
    torch.manual_seed(0)
    mesh = o3d.io.read_triangle_mesh(str(MESHES / stl))
    gen = torch.Generator().manual_seed(4)
    s = states(1, 1, gen)
    rot1 = quat_xyzw_to_matrix(s[0, 0, 3:7]).double().numpy()
    pos = s[0, 0, :3].double().numpy()
    m = copy.deepcopy(mesh)
    if name[-3:] == "tip":
        m.scale(0.001, center=np.array([0, 0, 0]))
        m.rotate(TIP_R0, center=np.array([0, 0, 0.02]))
        m.rotate(rot1, center=np.array([0, 0, 0.02]))
        m.translate(pos + np.array([0, 0, -0.02]))
    else:
        m.rotate(rot1, center=np.array([0, 0, 0]))
        m.translate(pos)
    o3d.utility.random.seed(0)
    n = 2000
    ref = np.stack([np.asarray(m.sample_points_uniformly(number_of_points=8).points) for _ in range(n)])
    pc = ImaginedPointCloud([(0, name, np.asarray(mesh.vertices), np.asarray(mesh.triangles))], [])
    ours = pc.robot_points(s.expand(n, 1, 13).clone()).double().numpy()  # (n, 8, 3)
    # Point k's triangle, in world coordinates: every sample of ours and of Open3D lies in its plane
    corners = pc.corners[0].double().numpy() @ rot1.T + pos  # (8, 3, 3)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    for pts in (ref, ours):
        assert np.abs(((pts - corners[None, :, 0]) * normal).sum(-1)).max() < 1e-5
    se = np.sqrt(ref.var(0) / n + ours.var(0) / n) + 1e-12
    assert (np.abs(ref.mean(0) - ours.mean(0)) / se).max() < 5
    assert np.allclose(ours.std(0), ref.std(0), rtol=0.15, atol=1e-6)
