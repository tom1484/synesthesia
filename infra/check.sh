#!/usr/bin/env bash
# Project checks for `gpu-check` (mlinfra.yaml remote.check), run from the repo root: a
# PyTorch3D CUDA op in the Isaac Gym environment, and the feature-extraction environment
# (`python-feat`, Python 3.11). Isaac Gym itself is checked by the isaacgym recipe.
set -u
python3 - <<'PY'
import torch
if torch.cuda.is_available():
    from pytorch3d.ops import sample_farthest_points
    pts = torch.rand(2, 2048, 3, device="cuda")
    print("pytorch3d cuda op ok", tuple(sample_farthest_points(pts, K=128)[0].shape))
else:
    print("pytorch3d cuda op: skipped (no CUDA device)")
PY
if command -v python-feat >/dev/null 2>&1; then
  python-feat - <<'PY'
import sys
try:
    import torch, transformers
    print(f"python-feat {sys.version.split()[0]}: torch {torch.__version__}, transformers "
          f"{transformers.__version__}, CUDA available {torch.cuda.is_available()}")
except Exception as e:
    print("python-feat FAILED:", e)
PY
else
  echo "python-feat FAILED: not on PATH (the image lacks the feature-extraction environment)"
fi
