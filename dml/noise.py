"""Perception noise for evaluation (knowledge/plans/Noise and Expert-Label Experiments.md, part B).

One object, attached to the task as `task.dml_noise`, corrupts both sensors' images:
- the depth image, in upstream's `VecTask.fetch_camera_observations` (a `# dml:` hook) before the point
  cloud is built, so only the 512 camera points change (robot and touch points stay clean);
- the RGB policy image, in `RgbRig.capture`.

Kinds (`noise.kind`), each with a `level` (index into the per-kind level lists below):
- `dropout`: each pixel is lost independently with probability p, fresh every frame;
- `blobs`: clustered holes, discs of radius `blob_radius` (fraction of the view's width) placed at
  random until they cover a fraction a of the depth camera's view on average, fresh every frame;
  with `persistent` (dropout and blobs), each env's mask is drawn once per episode and held, like
  `occlude`'s rectangle: errors that relative control cannot average out (inspection S5);
- `occlude`: one rectangle covering a fraction a of the depth camera's view, fixed for an episode;
- `depth_sensor`: depth error growing with distance squared, lost pixels on depth edges, quantization;
- `rgb_sensor`: per-episode brightness and per-channel gain, blur, per-pixel Gaussian noise;
- `blind` (reference, level ignored): every depth pixel lost, every RGB pixel black;
- `object_hidden` (reference, level ignored): the object's points removed from the cloud (segmentation
  0 inside the crop box, in `points`), and the same pixels black on RGB (the depth view's mask, scaled).

`dropout`, `blobs` and `occlude` are the shared masks: the same distribution in the depth camera's normalized
view for both sensors. The two cameras share a pose and horizontal field of view (decision 0010); the
square RGB image covers the 4:3 depth view in its middle rows, plus a band above and below that the
depth camera does not see. Blobs and rectangles are drawn in the shared view; dropout applies to every
pixel. Random dropout barely reaches the depth policy: of about 1,075 pixels inside upstream's crop box,
farthest-point sampling keeps 512, and a max-pooled point network ignores repeats, so evenly thinned
points still trace the same surfaces. Blobs remove whole patches of surface, which sampling cannot
recover.
A lost depth pixel reads NaN (no return): its point is NaN and fails every comparison in upstream's crop
box, so it is dropped. (Not 0: that puts the point at the camera, which lies inside the crop box, so
farthest-point sampling always kept it as an outlier; the first noise evaluations, 2026-11-24, had this
bug.) Upstream pads clouds with fewer in-box points than it samples with zeros; a `# dml:` change in
`process_robot_pc` repeats the sampled points instead (clean frames always have enough). A lost RGB
pixel is black.

Pure torch: no Isaac Gym, so it is tested on the CPU (tests/test_noise.py).
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch

KINDS = ("none", "dropout", "blobs", "occlude", "depth_sensor", "rgb_sensor", "blind", "object_hidden")


LOST_DEPTH = float("nan")


class PerceptionNoise:
    def __init__(self, cfg: Any, num_envs: int, device: Any, seed: int = 0):
        self.kind = str(cfg.kind)
        if self.kind not in KINDS:
            raise ValueError(f"noise.kind must be one of {KINDS}, not {self.kind!r}")
        self.cfg, self.level, self.n = cfg, int(cfg.get("level", 0)), num_envs
        self.persistent = bool(cfg.get("persistent", False))
        if self.persistent and self.kind not in ("dropout", "blobs"):
            raise ValueError(f"noise.persistent applies to dropout and blobs, not {self.kind!r}")
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed) + 7919 * int(cfg.get("seed", 0)))
        self._episode_state = {}  # per hook: (last progress, rectangles or appearance factors)
        self.first_rects = {}  # per hook: the rectangles of each env's first episode (occlusion logging)
        self.last_object_mask = None  # object_hidden: (n, H, W) of the depth view, from the last `points` call

    # -- helpers -------------------------------------------------------------------------------------
    def _pick(self, name: str) -> float:
        values = list(self.cfg[name])
        if not 0 <= self.level < len(values):
            raise ValueError(f"noise.level {self.level} out of range for noise.{name} {values}")
        return float(values[self.level])

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _randn(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def _new_episodes(self, hook: str, progress: Optional[torch.Tensor]) -> torch.Tensor:
        """Envs whose episode started since this hook last ran (all of them the first time)."""
        last = self._episode_state.get(hook, (None, None))[0]
        if last is None or progress is None:
            fresh = torch.ones(self.n, dtype=torch.bool, device=self.device)
        else:
            fresh = progress.to(self.device) < last
        return fresh

    def _rectangles(self, hook: str, progress: Optional[torch.Tensor]) -> torch.Tensor:
        """(n, 4) rectangles u0, v0, u1, v1 in the depth camera's normalized view, redrawn per episode."""
        fresh = self._new_episodes(hook, progress)
        rects = self._episode_state.get(hook, (None, None))[1]
        if rects is None:
            rects = torch.zeros(self.n, 4, device=self.device)
        k = int(fresh.sum())
        if k:
            area = self._pick("occlude_area")
            aspect = torch.exp((self._rand(k) * 2 - 1) * math.log(2.0))  # width / height in [1/2, 2]
            w = torch.clamp(torch.sqrt(area * aspect), max=1.0)
            h = torch.clamp(area / w, max=1.0)
            u0 = self._rand(k) * (1 - w)
            v0 = self._rand(k) * (1 - h)
            rects[fresh] = torch.stack([u0, v0, u0 + w, v0 + h], dim=1)
        if hook not in self.first_rects:
            self.first_rects[hook] = rects.clone()
        self._remember(hook, progress, rects)
        return rects

    def _held(self, hook: str, progress: Optional[torch.Tensor], draw) -> torch.Tensor:
        """draw() (an (n, H, W) mask) every frame, or with `persistent` once per episode: redrawn only for
        the envs whose episode started since this hook last ran."""
        if not self.persistent:
            return draw()
        fresh = self._new_episodes(hook, progress)
        mask = self._episode_state.get(hook, (None, None))[1]
        if mask is None:
            mask = draw()
        elif bool(fresh.any()):
            mask = torch.where(fresh[:, None, None], draw(), mask)
        self._remember(hook, progress, mask)
        return mask

    def _remember(self, hook: str, progress: Optional[torch.Tensor], value: Any) -> None:
        last = None if progress is None else progress.to(self.device).clone()
        self._episode_state[hook] = (last, value)

    def rect_mask(self, rects: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """(n, H, W) True inside each env's rectangle, on an image of the depth view (H x W)."""
        return self._rect_mask(rects.to(self.device), height, width, 0.0, float(height))

    def _rect_mask(self, rects: torch.Tensor, height: int, width: int, row0: float, rows: float) -> torch.Tensor:
        """(n, H, W) True inside each env's rectangle; the view spans rows [row0, row0 + rows)."""
        u = (torch.arange(width, device=self.device) + 0.5) / width
        v = (torch.arange(height, device=self.device) + 0.5 - row0) / rows
        inside_u = (u[None, :] >= rects[:, 0:1]) & (u[None, :] < rects[:, 2:3])
        inside_v = (v[None, :] >= rects[:, 1:2]) & (v[None, :] < rects[:, 3:4])
        return inside_v[:, :, None] & inside_u[:, None, :]

    def _blob_mask(self, height: int, width: int, row0: float, rows: float) -> torch.Tensor:
        """(n, H, W) True inside any of this frame's discs. Positions in the shared view, distances in
        units of its width (the view is rows / width tall); the disc count gives an expected coverage
        of blob_area for overlapping discs, 1 - exp(-k pi r^2 / view area)."""
        r, area = float(self.cfg.blob_radius), self._pick("blob_area")
        aspect = rows / width
        k = max(1, int(round(-math.log(1 - area) * aspect / (math.pi * r * r))))
        cu = self._rand(self.n, k)
        cv = self._rand(self.n, k) * aspect
        u = (torch.arange(width, device=self.device) + 0.5) / width
        v = (torch.arange(height, device=self.device) + 0.5 - row0) / width
        mask = torch.zeros(self.n, height, width, dtype=torch.bool, device=self.device)
        for j in range(k):
            du = u[None, None, :] - cu[:, j, None, None]
            dv = v[None, :, None] - cv[:, j, None, None]
            mask |= du * du + dv * dv < r * r
        inside_view = (v >= 0) & (v < aspect)
        return mask & inside_view[None, :, None]

    # -- hooks ---------------------------------------------------------------------------------------
    def depth(self, depth: torch.Tensor, progress: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Upstream's depth images (n, H, W): Isaac Gym's negative distances along the view axis."""
        if self.kind in ("none", "rgb_sensor"):
            return depth
        if self.kind == "blind":  # reference: no camera input at all (robot and touch points stay)
            return torch.full_like(depth, LOST_DEPTH)
        if self.kind == "object_hidden":  # handled in `points`, which knows the crop box
            return depth
        out = depth.clone()
        n, h, w = out.shape
        if self.kind == "dropout":
            out[self._held("depth", progress, lambda: self._rand(n, h, w) < self._pick("dropout_p"))] = LOST_DEPTH
        elif self.kind == "blobs":
            out[self._held("depth", progress, lambda: self._blob_mask(h, w, 0.0, float(h)))] = LOST_DEPTH
        elif self.kind == "occlude":
            out[self._rect_mask(self._rectangles("depth", progress), h, w, 0.0, float(h))] = LOST_DEPTH
        elif self.kind == "depth_sensor":
            z = -out  # positive distance
            sigma = self._pick("depth_sigma_m") * (z / float(self.cfg.depth_ref_m)) ** 2
            z = z + sigma * self._randn(n, h, w)
            q = self._pick("depth_quant_m")
            if q > 0:
                z = torch.round(z / q) * q
            # depth edges: a jump of more than edge_jump_m to a 4-neighbor
            d = -depth
            jump = torch.zeros_like(d, dtype=torch.bool)
            jump[:, 1:, :] |= (d[:, 1:, :] - d[:, :-1, :]).abs() > float(self.cfg.edge_jump_m)
            jump[:, :-1, :] |= (d[:, 1:, :] - d[:, :-1, :]).abs() > float(self.cfg.edge_jump_m)
            jump[:, :, 1:] |= (d[:, :, 1:] - d[:, :, :-1]).abs() > float(self.cfg.edge_jump_m)
            jump[:, :, :-1] |= (d[:, :, 1:] - d[:, :, :-1]).abs() > float(self.cfg.edge_jump_m)
            lost = jump & (self._rand(n, h, w) < self._pick("edge_drop_p"))
            out = -z
            out[lost] = LOST_DEPTH
            missing = (depth == 0) | ~torch.isfinite(depth)  # no return already: leave as it was
            out[missing] = depth[missing]
        return out

    def points(self, pc: torch.Tensor, segmentation: torch.Tensor, bound: torch.Tensor) -> torch.Tensor:
        """Upstream's per-pixel points (n, H, W, 3), relative to the hand root, before the crop box.
        `object_hidden` makes the object's points (segmentation 0 inside the box) NaN, so they are cropped,
        and remembers them for the RGB hook; every other kind returns pc unchanged."""
        if self.kind != "object_hidden":
            return pc
        b = bound
        inbox = ((pc[..., 0] > b[0]) & (pc[..., 0] < b[1]) & (pc[..., 1] > b[2]) & (pc[..., 1] < b[3])
                 & (pc[..., 2] > b[4]) & (pc[..., 2] < b[5]))
        obj = inbox & (segmentation.reshape(inbox.shape) == 0)
        self.last_object_mask = obj
        return torch.where(obj.unsqueeze(-1), torch.full_like(pc, LOST_DEPTH), pc)

    def rgb(self, rgb: torch.Tensor, progress: Optional[torch.Tensor] = None,
            depth_aspect: float = 72 / 96) -> torch.Tensor:
        """Policy-camera images (n, H, W, 3) uint8. `depth_aspect`: the depth image's height / width."""
        if self.kind in ("none", "depth_sensor"):
            return rgb
        if self.kind == "blind":
            return torch.zeros_like(rgb)
        if self.kind == "object_hidden":
            if self.last_object_mask is None:  # no depth frame seen yet
                return rgb
            n, h, w, _ = rgb.shape
            dh, dw = self.last_object_mask.shape[1:]
            rows = int(round(w * depth_aspect))
            band = (h - rows) // 2
            up = torch.nn.functional.interpolate(self.last_object_mask.float().unsqueeze(1), size=(rows, w),
                                                 mode="nearest")[:, 0] > 0.5
            out = rgb.clone()
            out[:, band:band + rows][up.to(rgb.device)] = 0
            return out
        n, h, w, _ = rgb.shape
        if self.kind == "dropout":
            out = rgb.clone()
            out[self._held("rgb", progress, lambda: self._rand(n, h, w) < self._pick("dropout_p"))] = 0
            return out
        if self.kind == "blobs":
            rows = w * depth_aspect
            out = rgb.clone()
            out[self._held("rgb", progress, lambda: self._blob_mask(h, w, (h - rows) / 2, rows))] = 0
            return out
        if self.kind == "occlude":
            rows = w * depth_aspect  # same focal length: the depth view's rows in this image
            out = rgb.clone()
            out[self._rect_mask(self._rectangles("rgb", progress), h, w, (h - rows) / 2, rows)] = 0
            return out
        # rgb_sensor
        fresh = self._new_episodes("rgb", progress)
        factors = self._episode_state.get("rgb", (None, None))[1]
        if factors is None:
            factors = torch.ones(self.n, 3, device=self.device)
        k = int(fresh.sum())
        if k:
            b = 1 + (self._rand(k, 1) * 2 - 1) * self._pick("brightness")
            g = 1 + (self._rand(k, 3) * 2 - 1) * self._pick("channel_gain")
            factors[fresh] = b * g
        self._remember("rgb", progress, factors)
        x = rgb.float() * factors[:, None, None, :]
        blur = self._pick("blur_px")
        if blur > 0:
            x = gaussian_blur(x, blur)
        x = x + 255.0 * self._pick("pixel_sigma") * self._randn(*x.shape)
        return x.round().clamp(0, 255).to(torch.uint8)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (n, H, W, C) images, edges replicated."""
    radius = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    n, h, w, c = x.shape
    y = x.permute(0, 3, 1, 2).reshape(n * c, 1, h, w)
    y = torch.nn.functional.pad(y, (radius, radius, 0, 0), mode="replicate")
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1))
    y = torch.nn.functional.pad(y, (0, 0, radius, radius), mode="replicate")
    y = torch.nn.functional.conv2d(y, k.view(1, 1, -1, 1))
    return y.reshape(n, c, h, w).permute(0, 2, 3, 1)


def attach(task: Any, cfg: Any, seed: int = 0) -> Optional[PerceptionNoise]:
    """Attach `cfg` (the `noise` config group) to the task; returns None for kind none."""
    if cfg is None or str(cfg.get("kind", "none")) == "none":
        task.dml_noise = None
        return None
    task.dml_noise = PerceptionNoise(cfg, task.num_envs, task.device, seed)
    return task.dml_noise


def describe(cfg: Any) -> Tuple[str, str]:
    """(kind, level label) for logs and metrics variants."""
    kind = str(cfg.get("kind", "none"))
    if kind == "none":
        return kind, ""
    return kind, f"level{int(cfg.get('level', 0))}" + ("-persistent" if cfg.get("persistent", False) else "")
