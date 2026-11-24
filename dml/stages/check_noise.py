"""Inspection N1 (knowledge/plans/Results Inspection.md): what each perception-noise condition does to each
sensor's input, and to each policy's internal state and action, on identical frames.

The depth policy drives clean episodes (mean actions) on all 16 shapes in `check_noise.num_envs` envs. At
`check_noise.steps`, every condition is applied to copies of the same rendered depth and policy-camera
images. Blobs and rectangles share one geometry across the two sensors (both sensors' masks come from the
same random numbers); dropout is drawn at each sensor's own resolution. Camera points are rebuilt from the
depth image as upstream's `fetch_camera_observations` builds them, with the same 0.6% point noise for the
clean and the noisy version, so every difference comes from the condition.

Per condition (means over envs and steps, with 10/50/90% quantiles for the main ones):
- depth input: in-box pixels, object pixels lost (segmentation 0 inside the crop box), camera points
  before sampling, unique points after, short clouds (< 512 in-box points), Chamfer distance to the clean
  sampled cloud, coverage of the clean object surface by the noisy sampled cloud;
- each policy: cosine between its clean and noisy internal vector (the depth policy's 3D summary, the
  controls' PointNet output, the RGB policies' fused vector) and the size of its action change;
- mask agreement between the two sensors (IoU on the depth grid) and RGB PSNR;
- references on clean frames: each student's action distance from the depth policy.
Also counts, over every driving step, how often a clean frame has fewer than 512 in-box points.

Writes artifacts/noise_probe.json and artifacts/figures/<condition>.png.
"""
from __future__ import annotations

import dml.sim  # noqa: F401  (Isaac Gym before torch)

import glob
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from dml.noise import PerceptionNoise
from dml.paths import policy_checkpoint, run_checkpoints_dir
from dml.sim.cameras import apply_fixed_colors, make_rig, policy_camera_poses, policy_rgb_overrides
from dml.sim.env import compose_upstream, make_task
from dml.stages._main import Run, main

PALM_OFFSET = (5.7225e-01, 1.0681e-04, 1.7850e-01)  # upstream, for this task's observation type
CAM, ROBOT_END = 512, 680  # camera points [0, 512), imagined robot points [512, 680), touch points after


def resolve_run(name: str) -> str:
    hits = sorted(glob.glob(str(run_checkpoints_dir("x").parent / f"*-{name}")))
    if not hits:
        raise FileNotFoundError(f"no checkpoints for *-{name}")
    return Path(hits[-1]).name


def conditions(cfg) -> List[tuple]:
    out = [("none", 0)]
    sizes = {"blobs": len(cfg.blob_area), "occlude": len(cfg.occlude_area), "dropout": len(cfg.dropout_p),
             "depth_sensor": len(cfg.depth_sigma_m), "rgb_sensor": len(cfg.pixel_sigma)}
    for kind, n in sizes.items():
        out += [(kind, level) for level in range(n)]
    return out + [("object_hidden", 0), ("blind", 0)]  # references: the object's pixels, or all, removed


def camera_points(task, depth, seg, seed: int):
    """Upstream's camera points from a depth image (NaN pixels are lost). Returns the sampled (n, 512, 6)
    cloud in the palm frame, the per-pixel points (n, H, W, 3) in the same frame, and the in-box mask."""
    import pytorch3d.transforms
    from isaacgymenvs.utils.pc_utils import process_robot_pc
    pc = task.norm_pc_tensor * -depth.unsqueeze(-1)
    gen = torch.Generator(device=pc.device)
    gen.manual_seed(seed)  # the same 0.6% point noise for the clean and the noisy version
    pc = (1 + 0.006 * torch.randn(pc.shape, generator=gen, device=pc.device)) * pc
    pose = task.camera_pose_tensor.unsqueeze(1).unsqueeze(2)
    pc = pytorch3d.transforms.quaternion_apply(pose[..., 3:], pc)
    pc = pc + pose[..., :3] - task.root_state_tensor[task.hand_indices, :3].unsqueeze(1).unsqueeze(1)
    b = task.pc_bound
    inbox = ((pc[..., 0] > b[0]) & (pc[..., 0] < b[1]) & (pc[..., 1] > b[2]) & (pc[..., 1] < b[3])
             & (pc[..., 2] > b[4]) & (pc[..., 2] < b[5]))
    sampled = process_robot_pc(pc, task.pc_bound, num_sampled_points=task.num_point, segmentation=seg)
    empty = (sampled[:, :, :3] == 0).all(dim=2).all(dim=1)  # no camera point: filled by full_cloud
    offset = torch.tensor(PALM_OFFSET, device=pc.device)
    sampled[:, :, :3] -= offset
    sampled[empty] = float("nan")
    return sampled, pc - offset, inbox


def full_cloud(obs_cloud, cam):
    """The task's 808-point cloud with its camera points replaced; touch slots that copied the task's first
    camera point (no contact) copy the new first camera point instead, as upstream does."""
    out = obs_cloud.clone()
    empty = torch.isnan(cam).all(dim=2).all(dim=1)
    if bool(empty.any()):  # no camera point in the crop box: as upstream with the dml hook, robot points
        idx = torch.arange(CAM, device=cam.device) % (ROBOT_END - CAM)
        cam = cam.clone()
        cam[empty] = obs_cloud[empty][:, CAM + idx]
    touch = out[:, ROBOT_END:]
    pad = (touch == obs_cloud[:, :1]).all(dim=-1, keepdim=True)
    out[:, ROBOT_END:] = torch.where(pad, cam[:, :1].expand_as(touch), touch)
    out[:, :CAM] = cam
    return out


def nn_dist(a, b):
    """Mean distance from each point of a (P, 3) to its nearest point of b (Q, 3)."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(torch.cdist(a, b).min(dim=1).values.mean())


def load_rgb(run_id: str, device):
    from dml.policies.rgb import RGBPolicy
    state = torch.load(str(run_checkpoints_dir(run_id) / "best.pth"), map_location="cpu")
    p = SimpleNamespace(**state["policy"])
    model = RGBPolicy(state["obs_dim"], state["num_actions"], arch=p.arch, image_size=p.image_size,
                      patch_size=p.patch_size, token_dim=p.token_dim, fusion_hidden=p.fusion_hidden,
                      action_units=tuple(p.action_units))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def load_pc(run_id: str, device):
    from dml.policies.pointcloud import PointCloudPolicy
    state = torch.load(str(run_checkpoints_dir(run_id) / "best.pth"), map_location="cpu")
    model = PointCloudPolicy(state["obs_dim"], state["num_actions"], action_units=tuple(state["policy"]["action_units"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def quantiles(x: List[float]) -> Dict[str, float]:
    a = np.asarray([v for v in x if not (isinstance(v, float) and math.isnan(v))], dtype=np.float64)
    if a.size == 0:
        return {"mean": float("nan")}
    return {"mean": float(a.mean()), "p10": float(np.quantile(a, 0.1)), "p50": float(np.quantile(a, 0.5)),
            "p90": float(np.quantile(a, 0.9))}


def check_noise(run: Run) -> None:
    cfg, k = run.cfg, run.cfg.check_noise
    torch.set_grad_enabled(False)
    if cfg.cameras.get("kind") != "policy":
        raise ValueError("set cameras=policy")
    upstream = compose_upstream(list(cfg.task.upstream) + list(cfg.depth.get("upstream", [])) + [
        f"task.env.numEnvs={k.num_envs}", f"seed={cfg.seed}", "headless=True", "++task.enableCameraSensors=True",
    ] + policy_rgb_overrides(cfg.cameras))
    task = make_task(upstream)
    rig = make_rig(task, cfg.cameras)
    apply_fixed_colors(task, OmegaConf.to_container(cfg.colors, resolve=True))
    rig.set_transforms(*policy_camera_poses(task.num_envs, 0.0, 0.0, np.random.default_rng(cfg.cameras.shift_seed)))
    task.dml_noise = None

    from dml.sim.depth_policy import DepthPolicy
    depth_policy = DepthPolicy(upstream, task, policy_checkpoint(cfg.depth), stochastic=False)
    dev = task.rl_device
    rgb_runs = {name: resolve_run(r) for name, r in k.rgb_runs.items()}
    pc_runs = {name: resolve_run(r) for name, r in k.pc_runs.items()}
    rgb_models = {name: load_rgb(r, dev) for name, r in rgb_runs.items()}
    pc_models = {name: load_pc(r, dev) for name, r in pc_runs.items()}
    run.log(f"{task.num_envs} envs; RGB policies {rgb_runs}; point-cloud controls {pc_runs}")
    run.write_inputs({"depth": OmegaConf.to_container(cfg.depth, resolve=True), "rgb": rgb_runs, "pc": pc_runs})

    conds = conditions(cfg.noise)
    stats: Dict[str, Dict[str, list]] = {f"{c}{l}": {} for c, l in conds}
    refs: Dict[str, list] = {}
    inbox_counts: List[int] = []
    probe_steps = set(int(s) for s in k.steps)
    figures_done = set()

    def add(table, key, values):
        table.setdefault(key, []).extend(values if isinstance(values, list) else [values])

    obs = task.reset()["obs"]
    for t in range(max(probe_steps) + 1):
        out = depth_policy.forward(obs)
        obs = task.step(out["actions"])[0]["obs"]
        task.gym.start_access_image_tensors(task.sim)
        depth = torch.stack(task.depth_image_list).clone()
        seg = torch.stack(task.segmentation_image_list).clone()
        task.gym.end_access_image_tensors(task.sim)
        _, _, inbox0 = camera_points(task, depth, seg, seed=t)
        inbox_counts += inbox0.sum(dim=(1, 2)).tolist()
        if t not in probe_steps:
            continue

        so, cloud_obs = obs["student_obs"], obs["pointcloud"]
        rgb = rig.capture()
        cam_c, pts_c, inbox_c = camera_points(task, depth, seg, seed=10_000 + t)
        cloud_c = full_cloud(cloud_obs, cam_c)
        obj_c = inbox_c & (seg == 0)
        dp_c = depth_policy.forward({"student_obs": so, "pointcloud": cloud_c})
        pc_c = {n: m(cloud_c, so) for n, m in pc_models.items()}
        rgb_c = {n: m(rgb, so) for n, m in rgb_models.items()}
        # references on clean frames
        check = cloud_obs[:, :CAM, :3]
        add(refs, "rebuild_vs_task_mm", [1000 * nn_dist(cam_c[i, :, :3], check[i]) for i in range(task.num_envs)])
        add(refs, "depth_policy_action_norm", dp_c["mus"].clamp(-1, 1).norm(dim=-1).tolist())
        for n, o in {**rgb_c, **pc_c}.items():
            add(refs, f"action_gap_to_depth_policy:{n}",
                (o["mu"].clamp(-1, 1) - dp_c["mus"].clamp(-1, 1)).norm(dim=-1).tolist())
        add(refs, "object_pixels_in_box", obj_c.sum(dim=(1, 2)).tolist())

        for kind, level in conds:
            name = f"{kind}{level}"
            s = stats[name]
            if kind == "object_hidden":  # the object's in-box pixels lost; on RGB, the same pixels black
                d_n = torch.where(obj_c, torch.full_like(depth, float("nan")), depth)
                h, w = depth.shape[1:]
                band = (rgb.shape[1] - rgb.shape[2] * h // w) // 2
                up = F.interpolate(obj_c.float().unsqueeze(1), size=(rgb.shape[1] - 2 * band, rgb.shape[2]),
                                   mode="nearest")[:, 0] > 0.5
                r_n = rgb.clone()
                r_n[:, band:rgb.shape[1] - band][up] = 0
            else:
                ncfg = OmegaConf.merge(cfg.noise, {"kind": kind, "level": level})
                noise = PerceptionNoise(ncfg, task.num_envs, dev, seed=1000 * t + level)
                seed = int(torch.randint(0, 2**31 - 1, (1,)))
                noise.gen.manual_seed(seed)
                d_n = noise.depth(depth.clone())
                noise.gen.manual_seed(seed)
                noise._episode_state, noise.first_rects = {}, {}
                r_n = noise.rgb(rgb.clone())

            cam_n, pts_n, inbox_n = camera_points(task, d_n, seg, seed=10_000 + t)
            cloud_n = full_cloud(cloud_obs, cam_n)
            lost = ~torch.isfinite(d_n) | ~inbox_n
            add(s, "inbox_pixels", inbox_n.sum(dim=(1, 2)).tolist())
            add(s, "object_pixels_lost", ((obj_c & lost).sum(dim=(1, 2)).float()
                                          / obj_c.sum(dim=(1, 2)).clamp(min=1)).tolist())
            add(s, "short_cloud", (inbox_n.sum(dim=(1, 2)) < CAM).float().tolist())
            for i in range(task.num_envs):
                finite = cam_n[i, :, :3][torch.isfinite(cam_n[i, :, :3]).all(dim=-1)]
                uniq = torch.unique(finite, dim=0)
                add(s, "unique_points", len(uniq))
                add(s, "chamfer_noisy_to_clean_mm", 1000 * nn_dist(uniq, cam_c[i, :, :3]))
                add(s, "chamfer_clean_to_noisy_mm", 1000 * nn_dist(cam_c[i, :, :3], uniq))
                obj_pts = pts_c[i][obj_c[i]]
                if len(obj_pts):
                    near = (torch.cdist(obj_pts, uniq).min(dim=1).values < float(k.coverage_m)) if len(uniq) \
                        else torch.zeros(len(obj_pts), dtype=torch.bool)
                    add(s, "object_coverage", float(near.float().mean()))
            if kind == "depth_sensor":
                both = obj_c & torch.isfinite(d_n) & inbox_n
                add(s, "object_depth_error_mm", (1000 * (d_n - depth).abs()[both]).mean().item())

            dp_n = depth_policy.forward({"student_obs": so, "pointcloud": cloud_n})
            add(s, "cos:depth_policy", F.cosine_similarity(dp_n["summary"], dp_c["summary"], dim=-1).tolist())
            add(s, "action_change:depth_policy",
                (dp_n["mus"].clamp(-1, 1) - dp_c["mus"].clamp(-1, 1)).norm(dim=-1).tolist())
            add(s, f"action_change:depth_policy@t{t}",
                (dp_n["mus"].clamp(-1, 1) - dp_c["mus"].clamp(-1, 1)).norm(dim=-1).tolist())
            for n, m in pc_models.items():
                o = m(cloud_n, so)
                add(s, f"cos:{n}", F.cosine_similarity(o["fused"], pc_c[n]["fused"], dim=-1).tolist())
                add(s, f"action_change:{n}", (o["mu"].clamp(-1, 1) - pc_c[n]["mu"].clamp(-1, 1)).norm(dim=-1).tolist())
            for n, m in rgb_models.items():
                o = m(r_n, so)
                add(s, f"cos:{n}", F.cosine_similarity(o["fused"], rgb_c[n]["fused"], dim=-1).tolist())
                add(s, f"action_change:{n}", (o["mu"].clamp(-1, 1) - rgb_c[n]["mu"].clamp(-1, 1)).norm(dim=-1).tolist())
                if n == "dino-da_act":
                    add(s, f"action_change:{n}@t{t}", (o["mu"].clamp(-1, 1) - rgb_c[n]["mu"].clamp(-1, 1)).norm(dim=-1).tolist())

            rgb_changed = (r_n != rgb).any(dim=-1)
            add(s, "rgb_pixels_changed", rgb_changed.float().mean(dim=(1, 2)).tolist())
            mse = ((r_n.float() - rgb.float()) ** 2).mean(dim=(1, 2, 3))
            add(s, "rgb_psnr_db", (10 * torch.log10(255.0 ** 2 / mse.clamp(min=1e-6))).tolist())
            if kind in ("blobs", "occlude"):  # the same geometry on both sensors: compare on the depth grid
                h, w = depth.shape[1:]
                band = (rgb.shape[1] - rgb.shape[2] * h // w) // 2
                rows = slice(band, rgb.shape[1] - band)
                black = ((r_n[:, rows].sum(dim=-1) == 0) & (rgb[:, rows].sum(dim=-1) != 0)).float().unsqueeze(1)
                black = F.interpolate(black, size=(h, w), mode="nearest")[:, 0] > 0.5
                dl = ~torch.isfinite(d_n)
                iou = (black & dl).sum(dim=(1, 2)).float() / (black | dl).sum(dim=(1, 2)).clamp(min=1)
                add(s, "mask_iou_depth_vs_rgb", iou.tolist())
                add(s, "object_pixels_lost_rgb", ((obj_c & black).sum(dim=(1, 2)).float()
                                                  / obj_c.sum(dim=(1, 2)).clamp(min=1)).tolist())
            if name not in figures_done:
                save_figure(run.artifact(f"figures/{name}.png"), name, cam_c, cam_n, rgb, r_n, d_n, int(k.figure_envs))
                figures_done.add(name)
        run.log(f"step {t}: probed {len(conds)} conditions")

    counts = np.asarray(inbox_counts)
    result = {
        "conditions": {name: {key: quantiles(v) for key, v in s.items()} for name, s in stats.items()},
        "references": {key: quantiles(v) for key, v in refs.items()},
        "clean_inbox_pixels": {"frames": int(counts.size), "short_share": float((counts < CAM).mean()),
                               "min": int(counts.min()), "p1": float(np.quantile(counts, 0.01)),
                               "median": float(np.median(counts))},
    }
    import json
    run.artifact("noise_probe.json").write_text(json.dumps(result, indent=1))
    run.log(f"clean frames with < 512 in-box points: {result['clean_inbox_pixels']}")
    for name, s in result["conditions"].items():
        c = lambda key: s.get(key, {}).get("mean", float("nan"))  # noqa: E731
        run.log(f"{name:14s} object lost {c('object_pixels_lost'):.3f}  unique {c('unique_points'):6.1f}  "
                f"coverage {c('object_coverage'):.3f}  chamfer {c('chamfer_clean_to_noisy_mm'):5.1f} mm  "
                f"depth cos {c('cos:depth_policy'):.3f} act {c('action_change:depth_policy'):.3f}  "
                + "  ".join(f"{n} cos {c('cos:' + n):.3f} act {c('action_change:' + n):.3f}" for n in rgb_models))
    run.write_metrics({"clean_short_share": result["clean_inbox_pixels"]["short_share"]}, variant="noise-probe")


def save_figure(path, name, cam_c, cam_n, rgb, r_n, d_n, envs: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(envs, 4, figsize=(16, 4 * envs), squeeze=False)
    for i in range(envs):
        c, n = cam_c[i, :, :3].cpu().numpy(), cam_n[i, :, :3].cpu().numpy()
        for j, (a, b, label) in enumerate(((0, 2, "x-z"), (1, 2, "y-z"))):
            ax = axes[i][j]
            ax.scatter(c[:, a], c[:, b], s=2, c="0.7", label="clean")
            ax.scatter(n[:, a], n[:, b], s=2, c="tab:red", label=f"{name}")
            ax.set_title(f"env {i} camera points {label}")
            ax.set_aspect("equal")
            ax.legend(loc="upper right", fontsize=7)
        axes[i][2].imshow(r_n[i].cpu().numpy())
        axes[i][2].set_title("policy camera (noisy)")
        d = (-d_n[i]).cpu().numpy()
        axes[i][3].imshow(np.where(np.isfinite(d), d, np.nan), cmap="viridis", vmin=0.2, vmax=1.2)
        axes[i][3].set_title("depth (lost: blank)")
        for ax in axes[i][2:]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main("check_noise", check_noise)
