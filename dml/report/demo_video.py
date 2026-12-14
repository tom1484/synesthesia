"""Demo clips from an evaluation's policy-camera frames (dml/video.py, `evaluate.video_envs`).

    python -m dml.report.demo_video pick  VIDEO_DIR [--seconds 15]
    python -m dml.report.demo_video still VIDEO_DIR ENV STEP OUT.png
    python -m dml.report.demo_video grid  VIDEO_DIR OUT.mp4 --tiles ENV:START [ENV:START ...] [--seconds 15]
    python -m dml.report.demo_video grid-still VIDEO_DIR OUT.png --tiles ENV:STEP [ENV:STEP ...]

`pick` lists, per shape, each recorded episode's turns, the window of `--seconds` in which it turned the
most (start step and turns in it), and the share of the object its occlusion rectangle hides when the run
had one. `grid` puts up to four windows side by side (2 x 2), each scaled up from the policy's 224 x 224
image, labeled with the shape's name and a turn counter that starts at 0 with the clip. Frames are the
policy's own, one per 0.1 s control step, shown in real time. `grid-still` writes one such 2 x 2 image
(one frame per tile) with the shape names only, for a printed figure.

Needs Pillow, and imageio-ffmpeg (or an `ffmpeg` on PATH) to write mp4; nothing from Isaac Gym.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Held-out shapes of object set C (dml/cfg/splits/c_pilot.yaml), as the reports name them.
SHAPE_NAMES = {
    "set_obj5_block": "Block",
    "set_obj10_thin_block_corner": "Thin block",
    "set_obj12_cylinder_corner": "Cylinder",
    "set_obj14_irregular_block_cross": "Irregular block",
}


def shape_name(obj: str) -> str:
    return SHAPE_NAMES.get(obj, obj.replace("set_", "").replace("_", " "))


def load_index(video_dir: Path) -> Dict:
    with open(Path(video_dir) / "index.json") as f:
        return json.load(f)


def best_window(turns: np.ndarray, frames: int) -> Tuple[int, float]:
    """Start step and turns gained of the `frames`-step window that turns the most (the whole episode
    when it is shorter)."""
    if len(turns) <= frames:
        return 0, float(turns[-1] - turns[0]) if len(turns) else 0.0
    gain = turns[frames:] - turns[:-frames]
    start = int(np.argmax(gain))
    return start, float(gain[start])


def pick(video_dir: Path, seconds: float) -> List[Dict]:
    index = load_index(video_dir)
    frames = int(round(seconds / index["step_seconds"]))
    rows = []
    for ep in index["envs"]:
        turns = np.load(Path(video_dir) / ep["file"])["turns"]
        start, gain = best_window(turns, frames)
        rows.append({"env": ep["env"], "shape": shape_name(ep["object"]), "steps": ep["steps"],
                     "turns": round(ep["rotation_turns"], 2), "causes": ep.get("causes", []),
                     "window_start": start, "window_turns": round(gain, 2),
                     "object_hidden": ep.get("object_hidden_rgb")})
    return sorted(rows, key=lambda r: (r["shape"], -r["window_turns"]))


def _font(size: int):
    from PIL import ImageFont
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _label(draw, xy: Tuple[int, int], text: str, font, anchor: str = "la") -> None:
    """White text on a dark rounded pill; `anchor` as Pillow's (la: top-left, ra: top-right...)."""
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=font, anchor=anchor)
    pad = max(4, (y1 - y0) // 3)
    draw.rounded_rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), radius=pad, fill=(0, 0, 0, 160))
    draw.text(xy, text, font=font, anchor=anchor, fill=(255, 255, 255, 255))


def tile_frames(video_dir: Path, env: int, start: int, frames: int, scale: int) -> Tuple[List, np.ndarray, str]:
    """The window's images (Pillow, scaled up) and turns since its first frame, and the shape's name."""
    from PIL import Image
    index = load_index(video_dir)
    ep = next(e for e in index["envs"] if e["env"] == env)
    data = np.load(Path(video_dir) / ep["file"])
    images, turns = data["frames"][start:start + frames], data["turns"][start:start + frames]
    if len(images) < frames:
        raise ValueError(f"env {env}: only {len(images)} frames from step {start}, {frames} asked")
    size = (images.shape[2] * scale, images.shape[1] * scale)
    pil = [Image.fromarray(im).resize(size, Image.LANCZOS) for im in images]
    return pil, turns - turns[0], shape_name(ep["object"])


def compose(tiles: Sequence[Tuple[List, np.ndarray, str]], gap: int, background=(255, 255, 255),
            counters: bool = True) -> List:
    """Frames of a 2-column grid of tiles, each labeled with its shape (top left) and, with `counters`,
    turns (bottom left)."""
    from PIL import Image, ImageDraw
    w, h = tiles[0][0][0].size
    cols = 2 if len(tiles) > 1 else 1
    rows = (len(tiles) + cols - 1) // cols
    width, height = cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap
    font = _font(max(14, h // 16))
    out = []
    for k in range(len(tiles[0][0])):
        canvas = Image.new("RGB", (width, height), background)
        for i, (images, turns, name) in enumerate(tiles):
            x, y = (i % cols) * (w + gap), (i // cols) * (h + gap)
            tile = images[k].convert("RGBA")
            overlay = Image.new("RGBA", tile.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            m = h // 28
            _label(draw, (m + 4, m + 4), name, font)
            if counters:
                _label(draw, (m + 4, h - m - 4), f"{turns[k]:.1f} turns", font, anchor="ld")
            canvas.paste(Image.alpha_composite(tile, overlay).convert("RGB"), (x, y))
        out.append(canvas)
    return out


def write_mp4(images: List, path: Path, fps: float, repeat: int = 1) -> None:
    """H.264 mp4 (yuv420p, playable in slides); each image shown `repeat` times at `fps`."""
    w, h = images[0].size
    if w % 2 or h % 2:
        raise ValueError(f"H.264 needs even sizes, got {w} x {h}")
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("needs imageio-ffmpeg or ffmpeg on PATH")
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for im in images:
        raw = np.asarray(im.convert("RGB"), np.uint8).tobytes()
        for _ in range(repeat):
            proc.stdin.write(raw)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("video_dir", type=Path)
    p.add_argument("--seconds", type=float, default=15.0)
    s = sub.add_parser("still")
    s.add_argument("video_dir", type=Path)
    s.add_argument("env", type=int)
    s.add_argument("step", type=int)
    s.add_argument("out", type=Path)
    g = sub.add_parser("grid")
    g.add_argument("video_dir", type=Path)
    g.add_argument("out", type=Path)
    g.add_argument("--tiles", nargs="+", required=True, help="ENV:START (step) per tile, up to four")
    g.add_argument("--seconds", type=float, default=15.0)
    g.add_argument("--scale", type=int, default=2)
    g.add_argument("--gap", type=int, default=16)
    g.add_argument("--fps", type=float, default=30.0, help="output rate; each 0.1 s step is repeated to fill it")
    gs = sub.add_parser("grid-still")
    gs.add_argument("video_dir", type=Path)
    gs.add_argument("out", type=Path)
    gs.add_argument("--tiles", nargs="+", required=True, help="ENV:STEP per tile, up to four")
    gs.add_argument("--scale", type=int, default=2)
    gs.add_argument("--gap", type=int, default=16)
    a = ap.parse_args(argv)
    if a.cmd == "pick":
        for r in pick(a.video_dir, a.seconds):
            print(json.dumps(r))
    elif a.cmd == "still":
        from PIL import Image
        ep = next(e for e in load_index(a.video_dir)["envs"] if e["env"] == a.env)
        Image.fromarray(np.load(a.video_dir / ep["file"])["frames"][a.step]).save(a.out)
    elif a.cmd == "grid-still":
        tiles = [tile_frames(a.video_dir, int(t.split(":")[0]), int(t.split(":")[1]), 1, a.scale)
                 for t in a.tiles]
        compose(tiles, a.gap, counters=False)[0].save(a.out)
        print(f"{a.out}: {len(tiles)} tiles")
    else:
        step = load_index(a.video_dir)["step_seconds"]
        frames = int(round(a.seconds / step))
        tiles = [tile_frames(a.video_dir, int(t.split(":")[0]), int(t.split(":")[1]), frames, a.scale)
                 for t in a.tiles]
        repeat = max(1, int(round(a.fps * step)))
        write_mp4(compose(tiles, a.gap), a.out, fps=a.fps, repeat=repeat)
        print(f"{a.out}: {len(tiles)} tiles, {a.seconds:.0f} s")


if __name__ == "__main__":
    main()
