"""Measure what the RGB policy camera costs before recording at scale (Experiment Plan, step 3).
Needs Isaac Gym and a GPU.

    train --name cost_camera_n256_pc -- python -m dml.stages.camera_cost task=axis_x_pc \
        driver=expert_v1 camera_cost.num_envs=256

A policy (`driver`) runs the task with the policy camera (dml/cfg/cameras/policy.yaml) at the depth
camera's pose and the fixed colors. After `warmup` steps it times `steps` steps without rendering,
then `steps` steps rendering every env's camera every step. With `task=axis_x_pc` the depth policy's
inputs (808-point cloud built on the CPU, student observation) are on, as for paired-data.

Writes metrics.json (env-steps/s with and without the camera, time per capture, GPU memory, bytes per
recorded step raw and compressed) and figures/preview.png (sample frames).
"""
from __future__ import annotations

import dml.sim  # noqa: F401  (Isaac Gym before torch)

import io
import subprocess
import time
import zlib

import numpy as np
import torch
from omegaconf import OmegaConf

from dml.paths import policy_checkpoint
from dml.sim.cameras import apply_fixed_colors, make_rig, policy_camera_poses, policy_rgb_overrides
from dml.sim.driver import PolicyDriver, driver_inputs
from dml.sim.env import compose_upstream, make_task
from dml.stages._main import Run, main
from dml.stages.collect import save_preview


def gpu_memory_mib() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             stdout=subprocess.PIPE, timeout=10).stdout.decode()
        return float(out.split()[0])
    except Exception:
        return float("nan")


def compressed_sizes(frames: np.ndarray) -> dict:
    """Mean bytes per frame: zlib (level 1 and 6, what np.savez_compressed uses), PNG and JPEG q95."""
    out = {"raw": int(frames[0].nbytes),
           "zlib1": float(np.mean([len(zlib.compress(f.tobytes(), 1)) for f in frames])),
           "zlib6": float(np.mean([len(zlib.compress(f.tobytes(), 6)) for f in frames]))}
    try:
        from PIL import Image
        for fmt, kw in (("png", {}), ("jpeg_q95", {"quality": 95})):
            sizes = []
            for f in frames:
                buf = io.BytesIO()
                Image.fromarray(f).save(buf, format="PNG" if fmt == "png" else "JPEG", **kw)
                sizes.append(buf.tell())
            out[fmt] = float(np.mean(sizes))
    except ImportError:
        pass
    return out


def camera_cost(run: Run) -> None:
    cfg, c, cam = run.cfg, run.cfg.camera_cost, run.cfg.cameras
    if cam.get("kind") != "policy":
        raise ValueError("camera_cost measures the policy camera; use cameras=policy")
    with_camera = bool(c.get("with_camera", True))
    upstream = compose_upstream(list(cfg.task.upstream) + list(cfg.driver.get("upstream", [])) + [
        f"task.env.numEnvs={c.num_envs}", f"seed={cfg.seed}", "headless=True",
        "++task.enableCameraSensors=True",  # keeps the graphics device; see dml.sim.cameras
    ] + (policy_rgb_overrides(cam) if with_camera else []))
    task = make_task(upstream)
    mem_task = gpu_memory_mib()
    driver = PolicyDriver(upstream, task, policy_checkpoint(cfg.driver), stochastic=cfg.driver.stochastic)
    rig, groups = None, {}
    if with_camera:
        rig = make_rig(task, cam)
        pos, quat = policy_camera_poses(task.num_envs, cam.shift_m, cam.turn_deg,
                                        np.random.default_rng(cam.shift_seed))
        rig.set_transforms(pos, quat)
        groups = apply_fixed_colors(task, OmegaConf.to_container(cfg.colors, resolve=True))
    run.log(f"{task.num_envs} envs, task {cfg.task.name}, "
            + (f"camera {cam.width}x{cam.height} fov {cam.fov}; colored bodies {groups}" if with_camera
               else "no policy camera"))

    obs = task.reset()["obs"]
    for _ in range(c.warmup):
        obs = task.step(driver.act(obs))[0]["obs"]
    torch.cuda.synchronize()

    # Steps only. With upstream's cameras (point-cloud mode) upstream renders every camera after every
    # step, the policy camera included; in legacy mode nothing renders here.
    t0 = time.time()
    for _ in range(c.steps):
        obs = task.step(driver.act(obs))[0]["obs"]
    torch.cuda.synchronize()
    t_sim = time.time() - t0

    n = task.num_envs
    metrics = {"num_envs": n, "task": cfg.task.name, "with_camera": with_camera,
               "env_steps_per_s_steps_only": n * c.steps / t_sim}
    per_step = {"actions_float32": task.num_actions * 4}
    if isinstance(obs, dict):  # the depth policy's inputs (axis_x_pc)
        for key in ("pointcloud", "student_obs"):
            if key in obs:
                v = obs[key]
                per_step[f"{key}_float32"] = int(v[0].numel() * 4)
                per_step[f"{key}_shape"] = list(v.shape[1:])
    if with_camera:
        frames, t_capture = [], 0.0
        t0 = time.time()
        for k in range(c.steps):
            obs = task.step(driver.act(obs))[0]["obs"]
            t1 = time.time()
            rgb = rig.capture()
            torch.cuda.synchronize()
            t_capture += time.time() - t1
            if k % max(1, c.steps // c.sample_frames) == 0 and len(frames) < c.sample_frames:
                frames.append(rgb[: min(8, n)].cpu().numpy())
        t_cam = time.time() - t0
        sample = np.concatenate(frames)  # (sample_frames * up to 8, H, W, 3)
        save_preview(run.artifact("figures/preview.png"), sample[:: max(1, len(sample) // 32)][:32])
        np.save(run.artifact("figures/sample_frames.npy"), sample[:8])
        per_step["rgb"] = cam.width * cam.height * 3
        metrics.update({
            "camera": OmegaConf.to_container(cam, resolve=True),
            "env_steps_per_s_steps_and_capture": n * c.steps / t_cam,
            "capture_ms_per_step": 1000 * t_capture / c.steps,
            "rgb_bytes_per_frame": compressed_sizes(sample),
            "colored_bodies": groups,
        })
    metrics["gpu_memory_mib"] = {"after_task": mem_task, "end": gpu_memory_mib()}
    metrics["bytes_per_env_step"] = per_step
    run.log(f"metrics: {metrics}")
    run.write_inputs({"driver": driver_inputs(cfg.driver)})
    run.write_metrics(metrics, variant=f"{cfg.task.name}-n{n}-{'camera' if with_camera else 'nocamera'}")


if __name__ == "__main__":
    main("camera_cost", camera_cost)
