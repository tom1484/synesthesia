"""Check task.env.vectorImaginedPc (isaacgymenvs/utils/imagined_pc.py) against upstream's per-env loop
in VecTask.fetch_imagined_pointcloud, on the live axis task driven by expert-v2.

At several states along an episode, both versions are called many times on the same simulator state
(nothing steps in between), and must agree:
- robot points: same shape, dtype and type channels; for every (env, link, point index), the mean
  over draws agrees between versions (z-scores look standard normal) and so does the spread. Per
  point index, because Open3D gives each of a link's 8 points its own fixed triangle, so the 8 are
  not draws from one distribution;
- touch points: zeros in exactly the envs with no triggered sensor; otherwise one block of 8 points
  per triggered sensor, in the same sensor order in both versions, each block inside its sensor's
  0.003011 x 0.01 x 0.02 box, and the rest padded with the first point.
It also times both. Needs Isaac Gym and a GPU:

    python -m dml.sim.check_imagined_pc [--envs 64] [--states 8] [--gap 25] [--draws 20]
"""
from __future__ import annotations

import argparse
import sys
import time

import dml.sim  # noqa: F401  (Isaac Gym before torch)

import torch
from isaacgym import gymtorch

from dml.paths import policy_checkpoint
from dml.sim.driver import PolicyDriver
from dml.sim.env import compose_upstream, make_task
from dml.stages._main import load_config
from isaacgymenvs.utils.imagined_pc import CONTACT_BOX, POINTS_PER_LINK, TOUCH_POINTS, quat_xyzw_to_matrix


def draw(task, vector: bool, n: int):
    task.cfg["env"]["vectorImaginedPc"] = vector
    robot, touch = [], []
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        r, t = task.fetch_imagined_pointcloud()
        robot.append(r)
        touch.append(t)
    torch.cuda.synchronize()
    return torch.stack(robot), torch.stack(touch), (time.time() - t0) / n


def touch_blocks(touch, rb, sensor_body, half):
    """For each env and each 8-point block: the index (into sensor_body) of the sensor whose box holds
    all 8 points, or -1. touch (N, 128, 3), rb (N, bodies, 13)."""
    n = touch.shape[0]
    blocks = touch.reshape(n, TOUCH_POINTS // POINTS_PER_LINK, POINTS_PER_LINK, 3)
    state = rb[:, sensor_body]
    rot = quat_xyzw_to_matrix(state[..., 3:7])  # (N, S, 3, 3)
    # local[n, b, s, k] = R_s^T (p - pos_s)
    d = blocks[:, :, None] - state[:, None, :, None, :3]  # (N, B, S, K, 3)
    local = torch.einsum("nbski,nsij->nbskj", d, rot)
    inside = (local.abs() <= half + 1e-5).all(-1).all(-1)  # (N, B, S)
    return torch.where(inside.any(-1), inside.float().argmax(-1), torch.full_like(inside[..., 0], -1, dtype=torch.long))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--states", type=int, default=8)
    ap.add_argument("--gap", type=int, default=25, help="policy steps between checked states")
    ap.add_argument("--draws", type=int, default=20, help="calls of each version per state")
    args = ap.parse_args()

    cfg = load_config(["driver=expert_v2", "task=axis_x_pc"])
    upstream = compose_upstream(list(cfg.task.upstream) + list(cfg.driver.upstream) + [
        f"task.env.numEnvs={args.envs}", "seed=0", "headless=True", "++task.enableCameraSensors=True"])
    task = make_task(upstream)
    driver = PolicyDriver(upstream, task, policy_checkpoint(cfg.driver), stochastic=False)
    half = torch.tensor(CONTACT_BOX, device=task.device) / 2

    obs = task.reset()["obs"]
    zs, ratios, failures, t_loop, t_vec, triggered_total = [], [], [], [], [], 0
    for s in range(args.states):
        for _ in range(args.gap):
            obs = task.step(driver.act(obs))[0]["obs"]
        robot_l, touch_l, dt_l = draw(task, False, args.draws)
        robot_v, touch_v, dt_v = draw(task, True, args.draws)
        t_loop.append(dt_l)
        t_vec.append(dt_v)
        ipc = task._imagined_pc  # built by the first vectorized call
        rb = gymtorch.wrap_tensor(task.gym.acquire_rigid_body_state_tensor(task.sim)).reshape(task.num_envs, -1, 13)

        # types, shapes, channels
        for name, a, b in (("robot", robot_l, robot_v), ("touch", touch_l, touch_v)):
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                failures.append(f"state {s}: {name} {tuple(a.shape)} {a.dtype} {a.device} vs "
                                f"{tuple(b.shape)} {b.dtype} {b.device}")
            if not torch.equal(a[..., 3:], b[..., 3:]):
                failures.append(f"state {s}: {name} type channels differ")

        # robot points: per (env, point) mean and spread over the draws
        pl, pv = robot_l[..., :3], robot_v[..., :3]  # (D, N, L*8, 3)
        m = args.draws
        se = (pl.var(0) / m + pv.var(0) / m).sqrt().clamp_min(1e-9)
        zs.append(((pl.mean(0) - pv.mean(0)) / se).flatten())
        ratios.append((pv.std(0) / pl.std(0).clamp_min(1e-9)).flatten())

        # touch points
        contacts = task.obs_buf[:, 45:61] != 0
        trig = contacts[:, ipc.sensor_slot]  # (N, S) in rigid-body-dict order
        n_trig = trig.sum(1)
        triggered_total += int(n_trig.sum())
        for name, touch in (("loop", touch_l), ("vec", touch_v)):
            for d in range(args.draws):
                xyz = touch[d, ..., :3]
                zero = (xyz == 0).all(-1).all(-1)
                if not torch.equal(zero, n_trig == 0):
                    failures.append(f"state {s} {name}: zero rows in envs {zero.nonzero().flatten().tolist()}, "
                                    f"no contact in {(n_trig == 0).nonzero().flatten().tolist()}")
                    continue
                blocks = touch_blocks(xyz, rb, ipc.sensor_body, half)
                for e in (n_trig > 0).nonzero().flatten().tolist():
                    k = int(n_trig[e])
                    want = trig[e].nonzero().flatten()
                    if not torch.equal(blocks[e, :k], want):
                        failures.append(f"state {s} {name} env {e}: blocks in sensors {blocks[e, :k].tolist()}, "
                                        f"triggered {want.tolist()}")
                    pad = xyz[e, k * POINTS_PER_LINK:]
                    if not torch.equal(pad, xyz[e, :1].expand_as(pad)):
                        failures.append(f"state {s} {name} env {e}: padding is not the first point")
        print(f"state {s}: {int((n_trig > 0).sum())} of {task.num_envs} envs touching, "
              f"{int(n_trig.sum())} sensors; loop {dt_l * 1e3:.1f} ms, vectorized {dt_v * 1e3:.2f} ms per call",
              flush=True)

    z = torch.cat(zs)
    r = torch.cat(ratios)
    za = z.abs()
    print(f"robot points: {z.numel()} (env, point, axis) means; |z| mean {za.mean():.3f} (normal: 0.798), "
          f"z std {z.std():.3f}, |z| > 4 for {(za > 4).float().mean() * 100:.3f}%")
    print(f"robot points: spread ratio vectorized/loop median {r.median():.3f}, "
          f"5-95% {r.quantile(0.05):.3f}-{r.quantile(0.95):.3f}")
    print(f"touch: {triggered_total} triggered sensor-states checked; time per call: loop "
          f"{sum(t_loop) / len(t_loop) * 1e3:.1f} ms, vectorized {sum(t_vec) / len(t_vec) * 1e3:.2f} ms")
    # z over 20 + 20 draws is close to Student t with 38 degrees of freedom: |z| > 4 about 0.03%
    if not 0.7 < float(za.mean()) < 0.9 or float((za > 4).float().mean()) > 0.002:
        failures.append("robot point means differ more than sampling noise")
    if not 0.95 < float(r.median()) < 1.05:
        failures.append("robot point spreads differ")
    if triggered_total == 0:
        failures.append("no sensor was ever triggered; touch points unchecked")
    for f in failures[:30]:
        print("FAIL", f)
    print("FAILED" if failures else "OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
