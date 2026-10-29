# Infra Contract

What research code depends on from `infra/`. The authoritative reference is `infra/README.md`; usage
is in `infra/GUIDE.md`. This note lists only the guarantees and constraints that `dml/` relies on.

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

- Usage: `train --name NAME [--ckpt-auto SECS] -- CMD …`. The name is `[A-Za-z0-9._-]+`.
- `RUN_ID = <UTC YYYYmmdd-HHMMSS>-NAME`.
- The placeholders `{RUN_ID}`, `{CKPT_DIR}` and `{OUT_DIR}` in the command are substituted. The same
  values are exported as `MLINFRA_RUN_ID`, `MLINFRA_CKPT_DIR` and `MLINFRA_OUT_DIR`.
- Commands run in tmux with `PYTHONUNBUFFERED=1`.
- `metadata/` records the command, GPU, image digest, git commit and dirty flag at the last sync, a
  source tarball, and the exit code.

## `ckpt` / `data`

- **Uploads never delete anything in GCS.** `*.tmp`/`*.part` files are always skipped. While the run is
  training, files modified within the last 30 s are skipped too; once it has ended, `ckpt push`
  uploads everything. This is why checkpoints must be written atomically.
- **A run is safely in GCS** when `ckpt status` shows `ok` with no files left for the next upload.
  Each upload records `covered_until`, and the `gpu stop/destroy` preflight warns about checkpoint
  files newer than that.
- **`data push` happens only when run explicitly.** `data pull` verifies the local copy after
  downloading. Transfers are incremental and operate on whole names.

## Sync exclusions (both directions)

- **Repo-root directories:** `/runs/ /outputs/ /wandb/ /videos/ /checkpoints/ /datasets/ /pretrained/
  /demonstration-*/`.
- **Files anywhere:** `*.pth *.pt *.ckpt *.tmp`, plus caches, `.git`, and credential-like files.
- **Project additions:** extra patterns go in `.syncignore`.

## Environment

- **Image:** `infra/docker/IMAGE`, with Python 3.8, PyTorch 2.3.1 / CUDA 12.1, PyTorch3D 0.7.8,
  NumPy 1.20.3 and hydra-core 1.3.2. It also includes matplotlib and pandas.
- **Feature-extraction environment:** `python-feat` (`/opt/conda/envs/feat`), with Python 3.11,
  PyTorch 2.5.1 / CUDA 12.1, transformers 4.46.3 and hydra-core 1.3.2. It is used only by `extract`
  ([[decisions/0006 Teachers run in a separate Python 3.11 environment]]). Hugging Face weights cache
  under `HF_HOME=/workspace/pretrained/hf`. These are in the image built 2026-10-29, which is not pushed
  yet; on `dev` the same environment was installed from `infra/docker/locks-feat/`.
- **Isaac Gym** is installed per instance from GCS.
- **Changing dependencies:** edit `infra/docker/{environment.yml,requirements.in}`, run `lock.sh`,
  then `gpu image build --push`, and commit `infra/docker/`.
- **Validated GPU:** an RTX 3060 12 GB. The Baoding smoke run used 512 envs and about 3 GB.
- **Limits:** `max_instances: 2` and `max_price: 0.60` $/hr.
