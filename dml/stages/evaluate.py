"""Evaluate a policy on simulator episodes the way Robot Synesthesia does (Table I). Needs
Isaac Gym and a GPU.

    train --name R1-eval-s0 -- python -m dml.stages.evaluate exp=R1 seed=0

`evaluate.episodes` environments each run one episode of the task's full length (500 steps
at 10 Hz, 50 s) under the `driver` policy, with its mean actions unless `evaluate.stochastic`.
The task runs as configured for training, randomization (action noise, gravity, hand
stiffness) included, unless `evaluate.overrides` changes it. Upstream configures observation
noise too, but its VecTask.step never applies it, in training or here. Writes
artifacts/eval/episodes.jsonl and metrics.json (dml/evaluation.py).

Diagnostics: `evaluate.obs_rot_x` (rad) rotates the object orientation the policy observes about
the x axis, leaving the simulated object as it is; `evaluate.obs_quat_wrap` writes the observed
quaternion with w <= 0 once an episode has turned half a turn (same orientation, other sign; after
any obs_rot_x); `evaluate.trace` also writes every step of
every episode to artifacts/eval/trace.npz (dml/sim/evaluate.py, Trace). `evaluate.video_envs=N` (driver=rgb)
also writes the policy camera's frames of envs 0..N-1 to artifacts/eval/video/ (dml/video.py), for demo
videos; add `evaluate.overrides=[task.env.objectAssign=cycle]` to give env i shape i mod the set's size.
"""
from __future__ import annotations

import dml.sim  # noqa: F401  (Isaac Gym before torch)

import json

import numpy as np

import torch

from dml.evaluation import quat_about, rotate_observed_quat, summarize, wrap_observed_quat
from dml.paths import policy_checkpoint
from dml.sim.driver import PolicyDriver, driver_inputs
from dml.sim.env import compose_upstream, make_task
from dml.sim.evaluate import Trace, observed_quat_start, run_episodes
from dml.stages._main import Run, main


def summary_intervention(e, device, run: Run):
    """evaluate.summary for the depth policy (analysis G2): None (clean) or summary_fn(obs, summary)."""
    from dml.policies.summary_predictor import SummaryPredictor, summary_fn
    mode, predictor = str(e.get("summary", "clean")), None
    if mode in ("predicted", "mean") and e.get("summary_predictor"):
        from dml.paths import run_checkpoints_dir
        path = run_checkpoints_dir(e.summary_predictor) / "summary_predictor.pth"
        state = torch.load(str(path), map_location="cpu")
        predictor = SummaryPredictor.from_state(state).to(device).eval()
        run.log(f"summary predictor {path}: R2 {state.get('r2')}")
    fn = summary_fn(mode, predictor)
    if fn is not None:
        run.log(f"summary intervention: {mode}")
    return fn


def evaluate(run: Run) -> None:
    cfg, e = run.cfg, run.cfg.evaluate
    kind = cfg.driver.get("kind", "rl_games")
    extra = []
    if kind == "blind":  # the student observation only
        extra = ["task.env.is_distillation=True"]
    if kind == "rgb":  # the student observation, and a graphics device for the policy camera
        extra = ["task.env.is_distillation=True", "++task.enableCameraSensors=True"]
        if "task.env.legacy_obs=False" in cfg.task.upstream:  # task=axis_x_pc, as paired-data was recorded:
            from dml.sim.cameras import policy_rgb_overrides  # upstream's camera loop creates the policy camera
            extra += policy_rgb_overrides(cfg.cameras)
    objects = str(e.get("objects", "all"))  # all | train | heldout (the object-selection patch)
    from dml.stages.collect import object_subset_override
    extra += object_subset_override(objects, list(cfg.splits.heldout))
    upstream = compose_upstream(list(cfg.task.upstream) + list(cfg.driver.get("upstream", [])) + [
        f"task.env.numEnvs={e.episodes}", f"seed={cfg.seed}", "headless=True"] + extra + list(e.overrides))
    if cfg.get("cameras") is not None and cfg.cameras.get("jitter_m"):
        raise ValueError("cameras.jitter_m is for paired recording; evaluation uses shift_m and turn_deg")
    task = make_task(upstream)
    if kind == "rl_games":
        driver = PolicyDriver(upstream, task, policy_checkpoint(cfg.driver), stochastic=e.stochastic)
    elif kind == "depth":  # needs the point-cloud inputs: task=axis_x_pc
        from dml.sim.depth_policy import DepthPolicy
        driver = DepthPolicy(upstream, task, policy_checkpoint(cfg.driver), stochastic=e.stochastic,
                             summary_fn=summary_intervention(e, task.rl_device, run))
        cam = cfg.cameras
        if cam.get("shift_m") or cam.get("turn_deg"):
            # Experiment 4: move the depth camera itself (upstream's camera, handle 0 in every env); the
            # pose used to turn depth into points stays the calibrated one, as for a bumped camera.
            from isaacgym import gymapi
            from dml.sim.cameras import policy_camera_poses
            pos, quat = policy_camera_poses(task.num_envs, cam.shift_m, cam.turn_deg,
                                            np.random.default_rng(cam.shift_seed))
            for env, p_, q_ in zip(task.envs, pos, quat):
                task.gym.set_camera_transform(0, env, gymapi.Transform(gymapi.Vec3(*map(float, p_)),
                                                                      gymapi.Quat(*map(float, q_))))
            run.log(f"depth camera moved {cam.shift_m} m and turned {cam.turn_deg} deg")
        if e.get("exact_calibration", False):
            # Inspection S1: upstream turns depth into points with a pose off by about 1 cm in x and y per
            # env (its calibration noise, which the depth policy was trained with; the RGB camera has
            # none). This uses the camera's true position instead.
            if cam.get("shift_m") or cam.get("turn_deg"):
                raise ValueError("evaluate.exact_calibration is for the unshifted camera")
            true = [task.gym.get_camera_transform(task.sim, env, 0).p for env in task.envs]
            true = torch.tensor([[p.x, p.y, p.z] for p in true], dtype=torch.float, device=task.device)
            off = (task.camera_pose_tensor[:, :3] - true).norm(dim=1)
            if float(off.max()) > 0.1:  # the noise is N(0, 1 cm) in x and y: anything larger is a frame mix-up
                raise RuntimeError(f"camera transform not in the calibration's frame (offset {float(off.max()):.3f} m)")
            task.camera_pose_tensor[:, :3] = true
            run.log(f"exact calibration: pose error removed (was {off.mean() * 100:.2f} cm mean, "
                    f"{off.max() * 100:.2f} cm max)")
    elif kind == "rgb":
        from omegaconf import OmegaConf
        from dml.sim.cameras import apply_fixed_colors, make_rig, policy_camera_poses
        from dml.sim.driver import RGBDriver
        cam = cfg.cameras
        rig = make_rig(task, cam)
        rig.set_transforms(*policy_camera_poses(task.num_envs, cam.shift_m, cam.turn_deg,
                                                np.random.default_rng(cam.shift_seed)))
        apply_fixed_colors(task, OmegaConf.to_container(cfg.colors, resolve=True))
        driver = RGBDriver(task, rig, policy_checkpoint(cfg.driver))
        run.log(f"policy camera {cam.width}x{cam.height}, fov {cam.fov}, shift {cam.shift_m} m, "
                f"turn {cam.turn_deg} deg")
    elif kind == "blind":  # the blind student (policy.input=none)
        from dml.sim.driver import BlindDriver
        driver = BlindDriver(task, policy_checkpoint(cfg.driver))
    elif kind == "pc":  # the matched-budget depth control; needs task=axis_x_pc
        from dml.sim.driver import PointCloudDriver
        driver = PointCloudDriver(task, policy_checkpoint(cfg.driver))
    else:
        raise ValueError(f"driver.kind {kind!r}")
    from dml.noise import attach as attach_noise, describe as describe_noise
    noise_kind, noise_level = describe_noise(cfg.get("noise") or {})
    if attach_noise(task, cfg.get("noise"), seed=cfg.seed) is not None:
        run.log(f"perception noise: {noise_kind} {noise_level}")
    run.log(f"{task.num_envs} episodes of up to {task.max_episode_length} steps, "
            f"{'sampled' if e.stochastic else 'mean'} actions; objects {list(task.used_training_objects)}")

    start = observed_quat_start(task)
    q = quat_about(torch.tensor([1.0, 0.0, 0.0]), e.obs_rot_x).to(task.rl_device)

    def see(obs, turns):
        if e.obs_rot_x:
            obs = rotate_observed_quat(obs, start, q)
        return wrap_observed_quat(obs, start, turns) if e.obs_quat_wrap else obs

    if e.obs_rot_x:
        run.log(f"the policy sees the object rotated a further {e.obs_rot_x:.4f} rad about x")
    if e.obs_quat_wrap:
        run.log("after half a turn, the policy sees the object quaternion with w <= 0")
    trace = Trace(start) if e.trace else None
    occlusion = OcclusionLog(task) if e.get("occlusion_log") and noise_kind == "occlude" else None
    transform = e.obs_rot_x or e.obs_quat_wrap

    def see_all(obs, turns):
        if occlusion is not None:
            occlusion.first_frame()
        return see(obs, turns) if transform else obs

    frames = None
    if int(e.get("video_envs", 0)) > 0:
        if kind != "rgb":
            raise ValueError("evaluate.video_envs records the policy camera: driver=rgb only")
        from dml.video import FrameRecorder
        frames = FrameRecorder(min(int(e.video_envs), task.num_envs))
        run.log(f"recording the policy camera of envs 0-{frames.n - 1} for videos")
    episodes = run_episodes(task, driver.act, log=run.log,
                            see=see_all if transform or occlusion is not None else None, trace=trace,
                            watch=(lambda turns, active: frames.record(driver.last_rgb, turns))
                            if frames is not None else None)
    if occlusion is not None:
        occlusion.annotate(episodes, run.log)
    if frames is not None:
        frames.save(run.artifact("eval/video"), episodes)
        run.log(f"video frames written to {run.artifact('eval/video')}")
    with open(run.artifact("eval/episodes.jsonl"), "w") as f:
        f.writelines(json.dumps(ep) + "\n" for ep in episodes)
    if trace is not None:
        trace.save(run.artifact("eval/trace.npz"), task, episodes)
    # the timeout ends an episode after max_episode_length - 1 steps
    m = summarize(episodes, max_seconds=(task.max_episode_length - 1) * task.dt * task.control_freq_inv)
    run.log(f"CRR {m['crr']['mean']:.1f} ± {m['crr']['std']:.1f}, TTF {m['ttf_s']['mean']:.1f} ± "
            f"{m['ttf_s']['std']:.1f} s, ended by {m['ended_by']}, unexplained {m['ended_unexplained']}")
    run.write_inputs({"policy": driver_inputs(cfg.driver)})
    cam_variant = []
    if kind in ("rgb", "depth") and (cfg.cameras.get("shift_m") or cfg.cameras.get("turn_deg")):
        cam_variant = [f"shift={cfg.cameras.shift_m}m", f"turn={cfg.cameras.turn_deg}deg"]
    if str(e.get("summary", "clean")) != "clean":
        cam_variant = cam_variant + [f"summary={e.summary}"]
    variant = "+".join(["stochastic" if e.stochastic else "deterministic"] + list(e.overrides) + cam_variant
                       + ([f"obs_rot_x={e.obs_rot_x}"] if e.obs_rot_x else [])
                       + (["obs_quat_wrap"] if e.obs_quat_wrap else [])
                       + ([f"noise={noise_kind}-{noise_level}"] if noise_kind != "none" else [])
                       + ([f"objects={objects}"] if objects != "all" else [])
                       + (["exact_calibration"] if e.get("exact_calibration", False) else []))
    run.write_metrics({"policy": driver_inputs(cfg.driver), **m}, variant=variant, split=f"{objects}-objects")


class OcclusionLog:
    """Per episode under `noise.kind=occlude`: how much of the object its rectangle hides (inspection N2).

    The object's pixels: segmentation 0 (the hand is 2) and inside upstream's crop box, the pixels whose
    points can reach the depth policy, taken from the depth camera after the first step (the images are
    not rendered at reset). Each sensor draws its own rectangle (same distribution); the RGB one is
    logged too when an RGB policy drives. Both are in the depth view's normalized coordinates."""

    def __init__(self, task):
        self.task, self.object_pixels, self.calls = task, None, 0

    def first_frame(self):
        self.calls += 1
        if self.object_pixels is not None or self.calls < 2:
            return
        t = self.task
        t.gym.start_access_image_tensors(t.sim)
        seg = torch.stack(t.segmentation_image_list).clone()
        depth = torch.stack(t.depth_image_list).clone()
        t.gym.end_access_image_tensors(t.sim)
        self.object_pixels = (seg == 0) & in_crop_box(t, depth)

    def annotate(self, episodes, log):
        noise, obj = self.task.dml_noise, self.object_pixels
        n_obj = obj.sum(dim=(1, 2)).float()
        log(f"occlusion: object pixels in the crop box per env, mean {n_obj.mean():.0f}, min {n_obj.min():.0f}")
        for hook, rects in noise.first_rects.items():
            inside = noise.rect_mask(rects, obj.shape[1], obj.shape[2]).to(obj.device)
            hidden = ((inside & obj).sum(dim=(1, 2)).float() / n_obj.clamp(min=1)).tolist()
            for ep, r, h in zip(episodes, rects.tolist(), hidden):
                ep[f"occluder_{hook}"] = [round(x, 4) for x in r]
                ep[f"object_hidden_{hook}"] = round(h, 4)
            log(f"occlusion ({hook}): object hidden mean {sum(hidden) / len(hidden):.3f}, "
                f"fully hidden (>0.9) in {sum(h > 0.9 for h in hidden)} of {len(hidden)} episodes")
        for ep, k in zip(episodes, n_obj.tolist()):
            ep["object_pixels"] = int(k)


def in_crop_box(task, depth: torch.Tensor) -> torch.Tensor:
    """(n, H, W) True where a depth pixel's point lands in upstream's crop box, computed as upstream's
    `fetch_camera_observations` does (without its 0.6% point noise)."""
    import pytorch3d.transforms
    pc = task.norm_pc_tensor * -depth.unsqueeze(-1)
    pose = task.camera_pose_tensor.unsqueeze(1).unsqueeze(2)
    pc = pytorch3d.transforms.quaternion_apply(pose[..., 3:], pc)
    pc = pc + pose[..., :3] - task.root_state_tensor[task.hand_indices, :3].unsqueeze(1).unsqueeze(1)
    b = task.pc_bound
    return ((pc[..., 0] > b[0]) & (pc[..., 0] < b[1]) & (pc[..., 1] > b[2]) & (pc[..., 1] < b[3])
            & (pc[..., 2] > b[4]) & (pc[..., 2] < b[5]))


if __name__ == "__main__":
    main("evaluate", evaluate)
