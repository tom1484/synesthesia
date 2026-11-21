# dml: a batched version of VecTask.fetch_imagined_pointcloud (tasks/base/vec_task.py), enabled by
# task.env.vectorImaginedPc. Upstream loops over envs in Python and, per env, deep-copies 21 Open3D
# link meshes, transforms them and samples 8 points from each, then draws touch points with `random`:
# 175 env-steps/s at 256 envs on a 3090. Here every env is sampled at once on the device.
#
# It matches upstream in distribution, not bit for bit:
# - Robot points: Open3D's sample_points_uniformly does NOT draw triangles at random. It walks the
#   triangles in order with the cumulative area fraction F, and point k (of N = 8) goes to the first
#   triangle t with round(F[t]·N) > k (std::round, half away from zero); only the place inside that
#   triangle is random (barycentric sqrt trick). So each link's 8 points come from 8 fixed triangles,
#   chosen here once by the same rule (checked against Open3D 0.18: dml.sim.check_imagined_pc and
#   tests/test_imagined_pc.py). Upstream transforms the mesh first and samples after; here each
#   point is sampled in the link's frame and the pose applied after, which is equal in law (a rigid
#   motion and the tips' uniform 0.001 scale keep area ratios and uniformity inside a triangle).
# - Tip links (name ending 'tip') keep upstream's quirk: R1·R0·(0.001·p − c) + link_pos, with R0 a 90°
#   turn about z and c = (0, 0, 0.02). The other links: R1·p + link_pos.
# - Touch points: 8 per triggered sensor, uniform in a 0.003011 × 0.01 × 0.02 box in the sensor link's
#   frame, triggered sensors in rigid-body-dict order, padded to 128 with the first point. With no
#   contact, zeros, which fetch_camera_observations then replaces with a camera point.
# - Points are in rigid-body-dict order, like upstream's loop; one-hot type channels [1,0,0] (robot)
#   and [0,0,1] (touch); float32.
# Pure torch (no Isaac Gym, no Open3D) so it runs in the CPU tests (tests/test_imagined_pc.py).
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

POINTS_PER_LINK = 8
TOUCH_POINTS = 128
CONTACT_BOX = (0.003011, 0.01, 0.02)
TIP_CENTER = np.array([0.0, 0.0, 0.02])
TIP_R0 = np.array([[0.0, -1.0, 0.0],
                   [1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0]])


def quat_xyzw_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) from Isaac Gym's (x, y, z, w) quaternions, as
    utils/rotation3d.rot_matrix_from_quaternion (which upstream uses)."""
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(q.shape[:-1] + (3, 3))


def tip_local(vertices: np.ndarray) -> np.ndarray:
    """A tip mesh's vertices in the frame upstream's transform implies: R0·(0.001·p − c)."""
    return (0.001 * vertices - TIP_CENTER) @ TIP_R0.T


def open3d_triangles(corners: np.ndarray, n: int = POINTS_PER_LINK) -> np.ndarray:
    """The triangle each of Open3D's n sample_points_uniformly points falls in, in output order.

    Open3D (TriangleMesh::SamplePointsUniformlyImpl) turns the triangle areas into cumulative
    fractions F and fills points while point_idx < round(F[t]·n), triangle by triangle.
    corners: (T, 3, 3) float64.
    """
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    surface = np.add.accumulate(area)[-1]  # summed in order, as Open3D does
    frac = np.add.accumulate(area / surface)
    filled = np.floor(frac * n + 0.5)  # std::round for positive values
    tri = np.array([int(np.argmax(filled > k)) for k in range(n)])
    # Open3D leaves points it never fills at the origin; that would need filled[-1] < n.
    assert filled[-1] >= n and all(filled[t] > k for k, t in enumerate(tri)), "Open3D would leave points unfilled"
    return tri


class ImaginedPointCloud:
    """Robot and touch points for every env at once.

    mesh_links: (rigid-body index, name, vertices (V, 3), triangles (T, 3)) in rigid-body-dict order.
    sensor_links: (rigid-body index, contact slot) in rigid-body-dict order; the slot indexes the
    16 contact observations (obs_buf[:, 45:61]).
    """

    def __init__(self, mesh_links: Sequence[Tuple[int, str, np.ndarray, np.ndarray]],
                 sensor_links: Sequence[Tuple[int, int]], device="cpu"):
        assert len(sensor_links) * POINTS_PER_LINK <= TOUCH_POINTS, len(sensor_links)
        self.device = torch.device(device)
        self.mesh_body = torch.tensor([m[0] for m in mesh_links], dtype=torch.long, device=self.device)
        corners = []
        for _, name, verts, tris in mesh_links:
            verts = np.asarray(verts, dtype=np.float64)
            if name.endswith("tip"):
                verts = tip_local(verts)
            c = verts[np.asarray(tris, dtype=np.int64)]  # (T, 3 corners, 3)
            corners.append(c[open3d_triangles(c)])  # (8, 3, 3): the triangle of each point
        self.corners = torch.as_tensor(np.stack(corners), dtype=torch.float32, device=self.device)  # (L, 8, 3, 3)
        self.sensor_body = torch.tensor([s[0] for s in sensor_links], dtype=torch.long, device=self.device)
        self.sensor_slot = torch.tensor([s[1] for s in sensor_links], dtype=torch.long, device=self.device)
        self.box = torch.tensor(CONTACT_BOX, dtype=torch.float32, device=self.device)

    @classmethod
    def from_rigid_bodies(cls, rb_dict: Dict[str, int], meshes: Dict[str, Tuple[np.ndarray, np.ndarray]],
                          contact_sensor_names: List[str], device="cpu") -> "ImaginedPointCloud":
        """Link lists in upstream's loop order: rb_dict's order, skipping palm* and world; a contact
        sensor gives touch points when triggered; a link with a mesh (STL_FILE_DICT) gives 8 points."""
        mesh_links, sensor_links = [], []
        for name, index in rb_dict.items():
            if name[:4] == "palm" or name == "world":
                continue
            if name in contact_sensor_names:
                # Upstream checks the sensor before the mesh, so a sensor link never also gives mesh
                # points; none of the sensor names (*_fsr) has a mesh.
                assert name not in meshes, name
                sensor_links.append((index, contact_sensor_names.index(name)))
            elif name in meshes:
                verts, tris = meshes[name]
                mesh_links.append((index, name, verts, tris))
        return cls(mesh_links, sensor_links, device)

    def robot_points(self, rb_states: torch.Tensor) -> torch.Tensor:
        """(N, links·8, 3) points on the link meshes; rb_states (N, bodies, 13)."""
        n, links, k = rb_states.shape[0], len(self.mesh_body), POINTS_PER_LINK
        c = self.corners  # (L, K, 3 corners, 3)
        r1 = torch.rand(n, links, k, 1, device=self.device)
        r2 = torch.rand(n, links, k, 1, device=self.device)
        s = r1.sqrt()
        p = (1 - s) * c[:, :, 0] + s * (1 - r2) * c[:, :, 1] + s * r2 * c[:, :, 2]  # (N, L, K, 3)
        state = rb_states[:, self.mesh_body].to(torch.float32)
        rot = quat_xyzw_to_matrix(state[..., 3:7])
        world = torch.einsum("nlij,nlkj->nlki", rot, p) + state[:, :, None, :3]
        return world.reshape(n, links * k, 3)

    def touch_points(self, rb_states: torch.Tensor, contacts: torch.Tensor) -> torch.Tensor:
        """(N, 128, 3) touch points; contacts (N, 16), nonzero where a sensor is triggered."""
        n, sensors, k = rb_states.shape[0], len(self.sensor_body), POINTS_PER_LINK
        state = rb_states[:, self.sensor_body].to(torch.float32)
        rot = quat_xyzw_to_matrix(state[..., 3:7])
        u = (torch.rand(n, sensors, k, 3, device=self.device) - 0.5) * self.box
        pts = torch.einsum("nsij,nskj->nski", rot, u) + state[:, :, None, :3]
        triggered = contacts[:, self.sensor_slot] != 0  # (N, S)
        # Triggered sensors first, each group in rigid-body-dict order (a stable sort).
        order = torch.sort((~triggered).to(torch.int8), dim=1, stable=True).indices
        pts = torch.gather(pts, 1, order[:, :, None, None].expand(-1, -1, k, 3)).reshape(n, sensors * k, 3)
        if sensors * k < TOUCH_POINTS:
            pts = torch.cat([pts, pts.new_zeros(n, TOUCH_POINTS - sensors * k, 3)], dim=1)
        used = triggered.sum(dim=1) * k  # (N,)
        pad = torch.arange(TOUCH_POINTS, device=self.device)[None, :] >= used[:, None]
        pts = torch.where(pad[..., None], pts[:, :1].expand(-1, TOUCH_POINTS, -1), pts)
        return torch.where((used > 0)[:, None, None], pts, torch.zeros_like(pts))

    def __call__(self, rb_states: torch.Tensor, contacts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(all_pc (N, links·8, 6), fsr_pc (N, 128, 6)) as upstream's fetch_imagined_pointcloud returns."""
        robot = self.robot_points(rb_states)
        touch = self.touch_points(rb_states, contacts)
        robot = torch.cat([robot, _one_hot(robot, 0)], dim=-1)
        touch = torch.cat([touch, _one_hot(touch, 2)], dim=-1)
        return robot, touch


def _one_hot(points: torch.Tensor, channel: int) -> torch.Tensor:
    t = torch.zeros_like(points)
    t[..., channel] = 1
    return t
