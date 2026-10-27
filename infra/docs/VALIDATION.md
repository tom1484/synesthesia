# Validation log

What has been run, where, and what happened. "Local container" means the
built linux/amd64 image running under OrbStack on an Apple Silicon Mac, with
sshd started inside it and registered as the stand-in alias `lt`. It has no GPU.

## Environment resolution (2026-10-27)

| Component | Version | Source |
| --- | --- | --- |
| Base | ubuntu:22.04 @ `sha256:e0f80c82…` | Docker Hub, by digest |
| apt | snapshot `20261020T000000Z` | snapshot.ubuntu.com |
| Python | 3.8.20 | conda-forge |
| PyTorch / torchvision | 2.3.1 / 0.18.1, CUDA 12.1, cuDNN 8.9.2 | pytorch channel |
| PyTorch3D | 0.7.8 (`py38_cu121_pyt231`, prebuilt) | pytorch3d channel |
| NumPy | 1.20.3 (upstream pin; Isaac Gym needs < 1.24) | conda-forge |
| Pillow | 10.2.0 (10.3+ breaks with NumPy 1.20) | conda-forge |
| MKL | 2023.2.0 (< 2024.1 for pytorch-channel builds) | conda-forge |
| open3d / ray / hydra-core / gym | 0.18.0 / 2.10.0 / 1.3.2 / 0.23.1 | PyPI |
| tensorboard / tensorboardX / wandb | 2.14.0 / 2.6.2.2 / 0.24.2 | PyPI |
| gcloud CLI | 590.0.0 (sha256 pinned) | dl.google.com |

`pip check` passes, both in `lock.sh` and during the image build.

## Image (local build)

- [x] Builds for linux/amd64 on an arm64 Mac (OrbStack). About 9.8 GB uncompressed.
- [x] Every runtime import works on CPU: torch, torchvision, pytorch3d (+ops,
      transforms), open3d, ray, hydra, omegaconf, gym, tensorboard(X), wandb,
      scipy, PIL, imageio, matplotlib, pandas, iopath, fvcore.
- [x] Isaac Gym bindings (`gym_38.so`, `rlgpu_38.so`, PhysX GPU, carb plugin):
      the only unresolved library is `libcuda.so.1`, which the NVIDIA driver
      provides on GPU hosts.
- [x] `ws-init` installs Isaac Gym from the user's archive (checksum verified),
      `import isaacgym` works, and the `gymtorch` C++ extension compiles.
- [ ] Pushed to GHCR. Blocked: the `gh` token needs `write:packages`.

## Workflow tools (local container as instance `lt`)

- [x] `gpu init`: pushes tools, writes `instance.env`, uploads the Isaac Gym
      archive over SSH when there is no GCS, runs `ws-init`.
- [x] First `sync-up` (dry run and real), 450 files.
- [x] Local edit + instance edit to different files: `sync-up` copies the
      local one and reports the instance one. `sync-down` brings it back.
- [x] Same file edited on both sides: refused in both directions (exit 1).
      `gpu diff lt readme.md` shows both versions.
      `sync-down --force --only readme.md` resolves it.
- [x] A local deletion is reported but only applied with `--delete`.
- [x] `--force` makes the instance match local, overwriting edits made there.
- [x] Regression found and fixed: the unanchored `runs/` exclude skipped 22
      git-tracked `rl_games/configs/smac/runs/*.yaml` files. Unit test added.
- [x] `gpu git-push`: creates a repo on the instance at the last-synced
      commit with remote edits uncommitted; a commit there is fetched locally
      with `git fetch gpu-lt`.
- [x] `train`: tmux session, `{CKPT_DIR}` substitution, run metadata (command,
      synced commit + dirty flag, source snapshot), `exit.json`, and `train ls`
      shows running, then finished.
- [x] rl_games `save_checkpoint` writes via `.tmp` + rename.
- [x] `ckpt push` without GCS fails with a clear message, and `ckpt status`
      shows "never uploaded".
- [x] Pre-checks before stop/destroy flag the running training job and
      checkpoints not yet uploaded.
- [x] Unit tests: `python3 -m unittest discover -s infra/tests` (9 tests).

## Pending (needs a GPU, GHCR push access, or GCP billing)

- [ ] Smoke training run on a rented Vast GPU (`infra/smoke/teacher_axis_smoke.sh`)
- [ ] `gpu launch` via Vast CLI and via SkyPilot; two instances at once
- [ ] VS Code Remote-SSH; SSH disconnect without stopping training
- [ ] GCS: dataset pull, manual and periodic checkpoint upload, restore on a fresh instance
- [ ] stop / start / destroy; artifacts survive destroy
- [ ] Vulkan camera sensors (visual RL variants)
