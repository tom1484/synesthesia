# Infra Contract

What research code depends on from the GPU workflow. Since 2026-12-06 that is ml-infra, a separate
repo shared across projects, pinned as the submodule `infra/ml-infra` (its `README.md` is the
reference) and configured by `mlinfra.yaml`; this project's usage is in `infra/GUIDE.md`. The move
kept every guarantee below; a change to the pin can change them, so check this note when moving it.
This note lists only the guarantees and constraints that `dml/` relies on.

## Paths on an instance

| Path | Contents | Persistence |
| --- | --- | --- |
| `/workspace/project` | synced code; `train` runs commands here | git on the Mac + `gpu sync-up/down` |
| `/workspace/checkpoints/<RUN_ID>/` | `{CKPT_DIR}` | `ckpt` → `experiments/<RUN_ID>/checkpoints/` |
| `/workspace/outputs/<RUN_ID>/{logs,metadata,artifacts}/` | `{OUT_DIR}` | `ckpt` → `experiments/<RUN_ID>/{logs,metadata,artifacts}/` |
| `/workspace/datasets/<NAME>/` | dataset cache | `data pull/push NAME` ↔ `datasets/<NAME>/` |
| `/workspace/pretrained/<NAME>/` | model cache | `data pull/push NAME --pretrained` ↔ `pretrained/<NAME>/` |

GCS prefix: `gs://dml-final-512920-mlinfra/in-hand-rotation/`.

## `train`

- Usage: `train --name NAME [--ckpt-auto SECS] -- CMD …`. The name is `[A-Za-z0-9_-]+` (no `.`: tmux turns it into `_`).
- `RUN_ID = <UTC YYYYmmdd-HHMMSS>-NAME`.
- The placeholders `{RUN_ID}`, `{CKPT_DIR}` and `{OUT_DIR}` in the command are substituted. The same
  values are exported as `MLINFRA_RUN_ID`, `MLINFRA_CKPT_DIR` and `MLINFRA_OUT_DIR`.
- Commands run in tmux with `PYTHONUNBUFFERED=1` and `WANDB_DIR=$MLINFRA_OUT_DIR`.
- `metadata/` records the command, GPU, image digest, git commit and dirty flag at the last sync, a
  source tarball, and the exit code.
- `queue [--ckpt-auto SECS] [--stop-instance] JOBFILE` runs a file of `NAME CMD …` lines through
  `train`, one after another, and pushes each run when it ends. With `--stop-instance` it then stops
  the instance through Vast's per-instance API key (Vast only). Record:
  `/workspace/runtime/queues/<NAME>/`.

## `ckpt` / `data`

- **Uploads never delete anything in GCS.** `*.tmp`/`*.part` files are always skipped. While the run is
  training, files modified within the last 30 s are skipped too; once it has ended, `ckpt push`
  uploads everything. This is why checkpoints must be written atomically.
- **A run is safely in GCS** when `ckpt status` shows `ok` with no files left for the next upload.
  Each upload records `covered_until`, and the `gpu stop/destroy` preflight warns about checkpoint
  files newer than that.
- **`data push` happens only when run explicitly.** `data pull` verifies the local copy after
  downloading. Transfers are incremental and operate on whole names.

## W&B

- **Key:** `wandb.key_file` (default `~/.config/mlinfra/wandb-key`). `gpu init` copies it
  to the instance, and `ws-init` writes it into the `api.wandb.ai` entry of `/root/.netrc`. No key, no
  W&B: `dml` runs then log to TensorBoard only.
- **Defaults:** `WANDB_PROJECT` (`wandb.project` in `mlinfra.yaml`: `dml-final`) and `WANDB_ENTITY`
  (`wandb.entity`: `cchen3011-georgia-institute-of-technology`, set explicitly since 2026-12-06) are
  exported on every instance. `dml`'s `wandb.project` and `wandb.entity` default to them, and off an
  instance to `dml-final` and the key's own user.
- **Local files:** `/workspace/outputs/<RUN_ID>/wandb/`, not uploaded to GCS.
- **Check:** `gpu-check` reports whether the key is installed and accepted.
- **Status (2026-10-30):** online. Runs go to `cchen3011-georgia-institute-of-technology/dml-final`
  (the key's default entity). The first online run is `20261030-011801-V5-enc-vitt-s0`. Not yet
  tried: resuming a W&B run, and upstream training with the W&B flags.

## Sync exclusions (both directions)

- **Repo-root directories:** `/runs/ /outputs/ /wandb/ /videos/ /checkpoints/ /datasets/ /pretrained/
  /demonstration-*/`.
- **Files anywhere:** `*.pth *.pt *.ckpt *.tmp`, plus caches, `.git`, and credential-like files.
- **Project additions:** extra patterns go in `.syncignore`. Since 2026-12-06 `/demonstration-*/` is
  one of them (ml-infra's built-in list doesn't have it).

## Environment

- **Image:** `infra/docker/IMAGE`, with Python 3.8, PyTorch 2.3.1 / CUDA 12.1, PyTorch3D 0.7.8,
  NumPy 1.20.3 and hydra-core 1.3.2. It also includes matplotlib and pandas.
- **Feature-extraction environment:** `python-feat` (`/opt/conda/envs/feat`), with Python 3.11,
  PyTorch 2.5.1 / CUDA 12.1, transformers 4.46.3 and hydra-core 1.3.2. It is used only by `extract`
  ([[decisions/0006 Teachers run in a separate Python 3.11 environment]]). Hugging Face weights cache
  under `HF_HOME=/workspace/pretrained/hf`. Both are in the image `py38-cu121-8a9790f078a1` (pushed
  2026-10-29). Instance tools need no new image: `gpu init` installs ml-infra's into `/opt/mlinfra` on
  every instance (the image's own older copy is replaced).
- **Isaac Gym** is installed per instance from GCS (ml-infra's `isaacgym` recipe and asset).
- **Changing dependencies:** edit an environment's inputs in `infra/docker/`, run
  `gpu image lock rl|feat`, then `gpu image build --push`, and commit `infra/docker/`.
- **Validated GPU:** an RTX 3060 12 GB. The Baoding smoke run used 512 envs and about 3 GB.
- **Limits:** `max_instances: 2` and `max_price: 0.60` $/hr.
