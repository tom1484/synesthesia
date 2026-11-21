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
- [x] Pushed to GHCR (2026-10-27): `ghcr.io/tom1484/synesthesia-env:py38-cu121-63236f48550d`,
      4.39 GB compressed, 12 layers. The digest is in `infra/docker/IMAGE`. The package
      is public and pulls without logging in.

## GCS setup (`gpu gcs-setup`, 2026-10-27)

- [x] Bucket `gs://dml-final-512920-mlinfra` (US): public access prevention
      enforced, uniform bucket-level access.
- [x] Service account `mlinfra-instances`: `roles/storage.objectUser` on the
      bucket only, no project roles. Tested with its key: it can list, write
      and delete objects in the bucket. Listing the project's buckets and
      reading the bucket IAM policy are denied (403).
- [x] Isaac Gym archive uploaded to `shared/isaacgym/` (192 MiB, private).
- Needed `gcloud services enable iam.googleapis.com` on the new project.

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
- [x] Unit tests: `uv run --with pyyaml==6.0.2 python3 -m unittest discover -s infra/tests` (16 tests: sync planner, manifest, `gcs-setup` owner and `--key-only` paths with gcloud faked; 2026-11-02).

## On rented GPUs (2026-10-28)

Instances (all via `gpu launch`, Vast CLI backend):

| Alias | GPU | Driver | Location | $/hr incl. 60 GB disk |
| --- | --- | --- | --- | --- |
| `dev` (58027441) | RTX 3060 12 GB | 580.126.20 | US | 0.087 |
| `r2` (58030203) | RTX 3060 12 GB | 560.35.03 | British Columbia, CA | 0.075 |

- [x] Launch: image pull, SSH, `ws-init` (Isaac Gym from GCS, sha256
      verified, about 15 s for 192 MiB), initial sync of 474 files. About 6 min from
      `gpu launch` to ready.
- [x] `gpu-check`: CUDA 12.1 matmul, PyTorch3D CUDA op, Isaac Gym headless
      PhysX GPU sim, Vulkan device (`vulkaninfo`: RTX 3060, API 1.4.312), GCS.
- [x] **Baseline smoke test, Baoding teacher** (`infra/smoke/teacher_baoding_smoke.sh`:
      512 envs, 50 epochs) in `train` with `--ckpt-auto 60`. Exit code 0 after about
      4.5 min at 1,150–1,900 env-steps/s and about 3 GB GPU memory. Best reward
      went from −50.4 (epoch 20) to −32.9 (epoch 50).
- [x] **Upstream axis teacher fails** (`teacher_axis.sh` and the smoke
      version): `shape '[-1, 49, 3]' is invalid for input of size 73728`. This is
      an upstream bug (49 hard-coded rigid bodies; the axis task has 48). Fixed on
      2026-10-28, see the next item.
- [x] **Axis teacher after the contact fix** (2026-10-28, `dev`, run
      `20261028-154826-axis-smoke`, `infra/smoke/teacher_axis_smoke.sh`: x-axis,
      object set `C`, 512 envs, 50 epochs, `--ckpt-auto 300`). The contact tensor is
      `[512, 144]` (48 bodies), padded to 49. Exit code 0 after about 5 min at
      1,400–1,750 env-steps/s total. Best reward went from 0.34 to 16.53 at epoch 50,
      with no errors or NaNs in the log. Both checkpoints (about 7.1 MB each) are in GCS.
- [x] **Visual RL with camera sensors** (`teacher_baoding_visrl.sh` settings, 64
      envs, `legacy_obs=False`, `pc_mode=label`): ran headless on Vulkan,
      3 epochs, exit code 0, about 40 env-steps/s.
- [x] Periodic checkpoint upload: every 60 s while training, plus a final
      upload after the run ended (detected via `pane_dead`). Then the loop exits.
      A dry-run rsync showed nothing left to upload.
- [x] SSH disconnect: closed the SSH master connection mid-run. Training
      continued and a new session saw it at epoch 27.
- [x] VS Code Remote-SSH (`gpu code dev`): the VS Code server installed and
      connected.
- [x] Restore on a fresh instance (`r2`): `ckpt ls` and `ckpt pull` fetched 6/6 files,
      including one with `[...]` in its name. The sha256 matches `dev`. Training
      resumed from the epoch-50 checkpoint (`checkpoint=...`) and ran epochs
      51–60 (reward −32.9 → −23.1). Its checkpoints were uploaded, then pulled
      back onto `dev`.
- [x] Two instances at once (`dev` + `r2`).
- [x] Datasets: `data push` on `dev`, then `data pull` and `data verify` on `r2`
      (exit code 0). After a local edit, `data verify` exits 1 and names the file.
      The test dataset was removed afterwards.
- [x] stop/start (`dev`): runs, checkpoints, Isaac Gym, CUDA and sync state all
      survived. Status was refreshed after the restart.
- [x] destroy (`r2`): artifacts remain in GCS and were pulled onto `dev` afterwards.
- [ ] SkyPilot backend: **disabled**, see README "Known issues". Default
      SDK: fails before renting. vastai-sdk 1.9.1: rented an RTX PRO 6000 at
      $1.11/hr for an `RTX3090:1` request (destroyed after about 3 min).

Bugs found on the GPUs and fixed:

- `gpu launch --offer`: Vast's offer search ignores `id=`; now uses `ask_contract_id=`.
- Offer prices left out disk storage (`--storage`), so $0.056 listed vs $0.087 billed.
- `gpu ssh dev 'a; b'` quoted the whole command as one word.
- `gpu-check` reported an empty GCS prefix as unreachable.
- `train` lost a crash's traceback (Python 3.8 buffers stderr and Isaac Gym
  exits without flushing). Now sets `PYTHONUNBUFFERED=1`.
- `data` was not executable: macOS openrsync ignores `--chmod`. Fixed with
  chmod/chown after the tool upload, and the git mode set to 755.
- **`gpu destroy` on Vast did not destroy.** vastai 1.9.1 prompts, aborts, and
  still exits 0, while the CLI dropped the registry entry. Now passes `-y`
  and waits until the instance is gone before unregistering. The stray
  instance was caught by `gpu status` and destroyed.
- stop/destroy preflight: finished runs were reported as running, and pulled
  checkpoints as not uploaded.
- **`ckpt push` right after a run ended skipped its last checkpoints, and still
  reported success** (2026-10-28, run `20261028-154826-axis-smoke`). The 30 s
  settle rule applied to finished runs too, and nothing said files had been
  skipped. The preflight treated every file older than `last_success` (the end
  of the push) as uploaded, so `gpu destroy` would not have warned. The
  periodic uploader happened to upload the files a minute later. Fix:
  - `ckpt push` on an ended run uses settle 0.
  - Each upload records `covered_until` (push start minus settle) and how many
    checkpoint files are newer.
  - `ckpt status` and the log report those files.
  - The preflight compares against `covered_until`.

  Verified on `dev` with a throwaway run (deleted afterwards):
  - Ended run with a just-written file: uploaded, nothing pending.
  - Active run with a fresh file: skipped, `ok (1 file(s) left for the next upload)`, and the
    preflight warned about 1 file, although `last_success` was later than the file.
  - After the run ended: uploaded, no preflight warnings.
- A failed `sky launch` left a stale registry entry.

## Feature-extraction environment (2026-10-29)

- [x] `lock.sh feat` resolves `feat-environment.yml` + `feat-requirements.in` in 1.5 min, and `pip check`
      passes. Pins: Python 3.11.18, torch 2.5.1+cu121, transformers 4.46.3, numpy 1.26.4,
      hydra-core 1.3.2. The Isaac Gym locks are unchanged.
- [x] The image with both environments builds locally:
      `ghcr.io/tom1484/synesthesia-env:py38-cu121-62a04f3fc37b`, 3.5 min with the earlier layers cached.
- [x] **Push** (2026-10-29, from the user's terminal): `ghcr.io/tom1484/synesthesia-env:py38-cu121-8a9790f078a1`,
      7.42 GB compressed, 14 layers. The tag moved from `62a04f3fc37b` because the W&B tools changed
      `infra/remote/`, which is part of the image. An anonymous pull token reads the manifest, and its
      digest matches `infra/docker/IMAGE`.
  - Two earlier attempts from the agent's session failed. First, Docker's stored ghcr.io credential
    had expired (`unauthorized: User cannot be authenticated with the token provided`). Then, after
    the user logged in again: `error getting credentials ... keychain cannot be accessed because the
    current session does not allow user interaction`. Docker's credential helper (`osxkeychain`) can
    list the ghcr.io login but not read it from a non-interactive session, so pushes run from a
    normal terminal.
- [x] **On `dev` (previous image):** the same environment was installed from `locks-feat/` at
      `/opt/conda/envs/feat` with a `python-feat` link. micromamba took 12 s and pip 6 min.
      `python-feat` reports torch 2.5.1+cu121 with CUDA available and transformers 4.46.3.
- [x] **Throughput on the RTX 3060:**
  - DINOv2-L/14 at 224: about 40 images/s in float32 with TF32 matmuls (run `20261029-030640-V5-extract`).
  - Recording 224 × 224 RGB from 256 envs: about 600 env-steps/s (run `20261029-025350-D2p-collect-w0`).
- [x] **Instance shape:** this `dev` host has 72 CPUs and 188 GB RAM, so feature caches fit in page cache.

## W&B (2026-10-29, online 2026-10-30)

Checked on the Mac first, then online on `dev`.

- [x] wandb 0.24.2 (already in the Isaac Gym environment's lock) runs under Python 3.8 in a uv env:
      offline runs accept our run IDs (dots, hyphens, underscores) with `resume="allow"`. An explicit
      `mode=` argument overrides `WANDB_MODE`, so `dml.tracking` reads `WANDB_MODE` itself. Online
      without a key raises `UsageError: No API key configured`.
- [x] `tests/test_tracking.py`, 9 tests: mode resolution from `WANDB_API_KEY`, netrc and `WANDB_MODE`;
      the run's id, name, group, job type, config and infra metadata; steps a resumed run already
      has are skipped; a crash finishes the run with exit code 1; a failed start or finish keeps the
      run going; one real offline run. Full suite: 57 passed, 4 skipped under 3.8 with wandb; 62
      passed, 1 skipped under 3.11 without it.
- [x] `train_encoder` end to end on synthetic data with real wandb offline (CPU, 2 epochs): the W&B run
      is named after the run ID, the project defaults to `in-hand-rotation`, history and summary are
      recorded, and TensorBoard and `metrics.json` are unchanged. Offline runs ignore `resume`
      (wandb warns).
- [x] `ws-init`'s netrc update, run on a copy: keeps other machines, replaces the old key, mode 600.
- [x] `gpu-check`'s W&B section: with no key, `not configured`; with a made-up key,
      `key REJECTED ... AuthenticationError: API key verification failed`.
- [x] `instance.env` gets `WANDB_PROJECT` (`wandb.project`, else `project`), plus `WANDB_ENTITY`
      when `wandb.entity` is set.
- [x] **Online, on `dev`** (2026-10-30):
  - `gpu init` installs the key, and `gpu-check` prints `key accepted: user cchen3011, default entity
    cchen3011-georgia-institute-of-technology; runs go to cchen3011-georgia-institute-of-technology/dml-final`.
  - A full `train_encoder` run (`20261030-011801-V5-enc-vitt-s0`, the V5 repeat) appears on wandb.ai
    under its run ID, in project `dml-final`, group `V5`, job type `train_encoder`. Its config holds
    the stage config and the infra metadata (instance, image, GPU, commit). The first history point
    reached the server about a minute after it was logged. The run ended `finished`, with 380 history
    points up to step 14100 and a summary equal to `metrics.json`.
  - **New-format keys** (`wandb_v1_`, 86 characters) work with wandb 0.24.2: it accepts any key of 40
    or more characters and sends it as HTTP Basic auth (`api:<key>`). The first key saved was
    rejected (`401 invalid api key`) from the instance and from the Mac alike; a newly created key
    worked. W&B shows the full key only once, in the dialog after creating it.
- [ ] Rerunning a `train_encoder` run in the same checkpoint directory continues the same W&B run.
- [ ] Upstream `train.py` with `wandb_activate=True wandb_project=$WANDB_PROJECT wandb_name={RUN_ID}`.

## Queue and self-stop (2026-10-31, on `dev`)

- [x] Vast passes `CONTAINER_ID` and `CONTAINER_API_KEY` only to the container's main process
      (`/proc/1/environ`). SSH and tmux shells don't have them, and this image doesn't copy them to
      `/etc/environment`. Vast also writes the same key to `/root/.vast_api_key` at boot. It is not
      the account key (hashes compared, neither printed).
- [x] `vastai stop instance` sends `PUT /api/v0/instances/<id>/` with `{"state": "stopped"}` and a Bearer
      key (`--explain`, vastai 1.9.1). With the per-instance key, `GET /api/v0/instances/<id>/`
      returns 200.
- [x] A job file with a run name but no command is refused before anything starts.
- [x] Queue `qtest-a` (`--ckpt-auto 60 --stop-instance`), while a separate `train` run
      (`queuetest-outside`, `sleep 240`) was active:
  - Job 1 (`20261031-205315-queuetest-ok`) received `"two words"` as one argument and `{RUN_ID}`
    replaced; exit 0, uploaded.
  - Job 2 (`20261031-205344-queuetest-fail`) exited 3 and was uploaded; the queue went on.
  - The stop was skipped, naming the outside run in `stop` and in the log. `queue ls` shows `done`
    with each run's exit code.
- [x] Queue `qtest-b` (one job, `--stop-instance`, nothing else running), started 20:57:17:
  - The job (`20261031-205717-queuetest-stop`) was uploaded with its log and `exit.json`.
  - Vast showed the instance as stopping at about 20:58:23 and `exited` at 20:58:54, with no command
    from the Mac. `gpu status` shows `exited`.
- [x] Again on a new instance, `r1` (RTX 3090, 2026-10-31): queue `r1-cost` ran two R1 timing jobs
      (`20261031-234741-R1-cost-n4096`, `20261031-235603-R1-cost-n8192`; 28 min in all, both exit 0,
      both uploaded), then stopped the instance by itself at 00:17:53Z.
- [x] **The pinned image on a fresh instance** (`r1`, `py38-cu121-8a9790f078a1`): `gpu launch` pulled
      it, installed Isaac Gym from GCS and synced the code. `gpu-check` passed: headless PhysX on the
      GPU, Vulkan, GCS reachable, W&B key accepted.
- [x] `train stop` sent no Ctrl-C until 2026-11-21: `send-keys -t =<session>` is not a pane target
      ("can't find pane"); fixed to `=<session>:`. Found stopping `expert-v2` on `b4090`, where the
      queue's session was ended first to keep the instance up (`infra/GUIDE.md`, queue section).
- [ ] Not exercised: a failing stop request (5 attempts, 60 s apart, `stop` says `failed`), and
      `--stop-instance` off Vast (refused at start when there is no `CONTAINER_ID`).

## Pending

- [ ] SkyPilot backend (blocked on SkyPilot/vastai-sdk compatibility)
- [x] Push the image with the feature-extraction environment and the W&B tools (2026-10-29)
- [x] W&B online check (2026-10-30). Still open: resuming a W&B run, and the upstream `train.py` flags
- [x] The instance stops itself after queued runs: `queue --stop-instance` (2026-10-31)
- [x] Axis-task fix: padded to 49 contact slots (`knowledge/decisions/0003 Pad axis contact slots to 49.md`)
