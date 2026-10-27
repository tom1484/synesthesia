# infra: Vast.ai GPU workflow for in-hand-rotation

Disposable GPU instances on Vast.ai, a pinned Docker image for Isaac Gym
Preview 4, explicit two-way code sync, and checkpoints in Google Cloud Storage.
Spec: [`../workflow_setup.md`](../workflow_setup.md). Verified results:
[`docs/VALIDATION.md`](docs/VALIDATION.md).

```
local repo (git, primary) ── gpu sync-up/down ──> /workspace/project on each instance
GCS  <── ckpt push/auto ── /workspace/checkpoints, /workspace/outputs
GCS  ── data pull ──> /workspace/datasets, /workspace/pretrained
```

## One-time setup

| Step | Command |
| --- | --- |
| Put the CLI on PATH | `ln -s "$PWD/infra/bin/gpu" ~/.local/bin/gpu` (needs `uv`) |
| Config | `cp infra/config.example.yaml infra/config.yaml`, then edit it (git-ignored) |
| Vast API key | `vastai set api-key <KEY>` (in your own terminal) |
| SSH key for Vast | `gpu setup-ssh` (creates `~/.ssh/vast_ed25519`, registers it) |
| SkyPilot (optional backend) | `uv tool install "skypilot[vast]"`; `~/.sky/config.yaml` must contain `allowed_clouds: [vast]` |
| GCS (bucket + scoped key + Isaac Gym upload) | `gcloud auth login`, then `gpu gcs-setup` |
| Image | `gpu image build --push`, then commit `infra/docker/IMAGE` |

Isaac Gym Preview 4 is never put in the image. Download it from NVIDIA
yourself and set `isaacgym.archive`. `gpu gcs-setup` uploads it to your private
bucket. Without GCS, `gpu init` copies it to the instance over SSH.

## Daily use (local terminal)

```bash
gpu list --gpu RTX_4060,RTX_3060 --max-price 0.3   # browse offers
gpu launch dev                     # cheapest matching offer (asks to confirm the price)
gpu launch train1 --offer 28852199 # a specific offer from `gpu list`
gpu launch train2 --backend sky    # via SkyPilot (sky.accelerators in config)
gpu status
gpu ssh dev                        # shell; `gpu ssh dev nvidia-smi` runs a command
gpu code dev                       # VS Code Remote-SSH on /workspace/project
gpu tunnel dev 6006                # TensorBoard at localhost:6006

gpu sync-up dev   [-n] [--force] [--delete] [--only PATH...]
gpu sync-down dev [-n] [--force] [--delete] [--only PATH...]
gpu diff dev [PATH]                # what changed where / unified diff of one file

gpu stop dev | gpu start dev | gpu destroy dev
gpu init dev                       # re-push tools, config and credentials (idempotent)
```

`launch` registers the alias in `.mlinfra/instances.json` and writes the SSH
host `gpu-<alias>` to `~/.ssh/config.d/mlinfra.conf`. Plain `ssh gpu-dev`,
`rsync` and VS Code's host picker all work with that name. Lifecycle commands
go to whichever backend created the instance. SkyPilot never sees Vast-CLI
instances, and the other way round.

## On the instance

```bash
train --name x-axis --ckpt-auto 300 -- infra/smoke/teacher_axis_smoke.sh {CKPT_DIR}
train ls | train attach [RUN] | train stop [RUN]
ckpt push [RUN]                 # upload now (default: latest run)
ckpt auto RUN --interval 300    # periodic upload; final upload when the run ends
ckpt auto RUN --stop
ckpt status                     # last success / failures per run
ckpt ls [RUN] | ckpt pull RUN [--force]
data ls | data pull NAME [--pretrained] | data push NAME | data verify NAME
gpu-check                       # driver/CUDA/torch/pytorch3d/Isaac Gym/Vulkan/GCS diagnostics
```

`train` runs the command in tmux, so closing SSH or VS Code doesn't stop it.
Each run gets an ID (`20261027-153000-x-axis`), `{CKPT_DIR}` =
`/workspace/checkpoints/<RUN>`, and `/workspace/outputs/<RUN>/` with `logs/`
and `metadata/`. The metadata holds the command, GPU, image digest, the local
git commit and dirty flag at the last sync, and a tarball of the exact source.

Layout on every instance:

```
/workspace/project       code (synced; never touched by init)
/workspace/datasets      dataset cache       <- gs://B/P/datasets/
/workspace/pretrained    model cache         <- gs://B/P/pretrained/
/workspace/checkpoints   per-run checkpoints -> gs://B/P/experiments/RUN/checkpoints/
/workspace/outputs       per-run logs, metadata, artifacts -> gs://B/P/experiments/RUN/...
/workspace/runtime       instance state: instance.env, secrets/, sync/, status/
```

Resume on a fresh instance: `ckpt pull RUN`, then
`train --name resume -- infra/smoke/teacher_axis_smoke.sh {CKPT_DIR} checkpoint=/workspace/checkpoints/RUN/<...>/nn/<file>.pth`.

## How code sync stays safe

- Every sync hashes both trees (SHA-256 plus the executable bit) and compares
  each side against the *base*: the content both sides had after the last sync
  (`.mlinfra/sync/<alias>.json`). Timestamps are never used.
- Changed only at the source: copied. Changed only at the destination: kept,
  and reported as "run sync the other way". Changed on both sides: **conflict**,
  and nothing is overwritten unless you pass `--force` (source wins, can be
  narrowed with `--only`).
- Deletions are reported but only applied with `--delete`, and only for files
  the destination hasn't changed.
- Excluded (both directions): `.git`, run outputs (`runs/`, `outputs/`,
  `wandb/`, `*.pth`, `demonstration-*/`), caches, and credential-like files.
  Add project patterns to `.syncignore`.
- Each instance has its own base, so `dev` and `train1` never sync with each
  other implicitly.
- `stop`/`destroy` check for unsynced remote edits, running training and
  un-uploaded checkpoints before acting. `destroy` asks you to type the alias.

**Remote git commits.** `.git` is never file-synced. To commit on an instance,
run `gpu git-push dev` once. It sends local history to the instance (as
`local/*` branches) and sets up a git repo there, with `main` at the last
synced commit and your remote edits as uncommitted changes. Commit there, then
run `git fetch gpu-dev` locally and merge or cherry-pick `gpu-dev/main`. Run
`gpu git-push dev` again to send newer local commits.

## Credentials

| Secret | Where it lives | Reaches instances? |
| --- | --- | --- |
| Vast API key | `~/.config/vastai/vast_api_key` | Vast CLI path: no. **SkyPilot path: yes**, SkyPilot writes it to `~/.vast_api_key` on the instance |
| GCS | service account `mlinfra-instances`, `roles/storage.objectUser` on the bucket only | yes, key file in `/workspace/runtime/secrets` (mode 600) |
| Your gcloud login | `~/.config/gcloud` | no (SkyPilot is limited to `allowed_clouds: [vast]`) |
| W&B (optional) | `wandb.key_file` | yes, `/root/.netrc` |
| GitHub | `gh` login, local only | no (the image is public, so no pull credentials) |

Vast hosts are run by third parties. Anyone with root on a host can read
files in its containers. So: the GCS key can only reach one bucket. Rotate it
with `gcloud iam service-accounts keys list/delete` and `gpu gcs-setup` (after
removing the local key file). Prefer the Vast CLI backend when the Vast API
key matters. GCS soft delete (default 7 days) lets you recover objects that
were overwritten or deleted by mistake.

## Image

`infra/docker/Dockerfile` (build context `infra/`) is fully pinned: Ubuntu
22.04 by digest, apt from a dated `snapshot.ubuntu.com` snapshot, conda +
pip from `docker/locks/`, and gcloud by version and checksum. To change
dependencies, edit `docker/environment.yml` or `docker/requirements.in`, run
`docker/lock.sh`, then `gpu image build --push`. Tags are a hash of all build
inputs. Instances are always launched by digest (`infra/docker/IMAGE`).

## Changes to research code

- `rl_games/algos_torch/torch_ext.py`: `safe_save` writes `<file>.tmp` and
  renames it, so uploaders never see a half-written checkpoint.
- `infra/smoke/teacher_axis_smoke.sh`: new; the scaled-down baseline run.
- `.gitignore`: ignores `.mlinfra/`, `infra/config.yaml` and training outputs.
