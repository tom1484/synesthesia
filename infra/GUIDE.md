# GPU training for this project

This project trains on rented Vast.ai GPUs with **ml-infra**, the `gpu` CLI shared across the
user's projects (`tom1484/ml-infra` on GitHub, private). This repo pins the version it uses as a
git submodule, `infra/ml-infra`: inside this repo, whichever `gpu` you have installed runs that
copy (`ml_infra` in `mlinfra.yaml`; "Updating ml-infra" below). Its docs, in `infra/ml-infra/`,
cover everything that isn't specific to this project:

- `README.md` there: install, every command, credentials, where things live.
- `docs/GUIDE.md` there: a typical session (launch, sync, train, results, finish), collaborators,
  costs, troubleshooting.
- `docs/CONFIG.md` there: every `mlinfra.yaml` key.

This file covers what is specific to this project: its settings and accounts, the image with its
two Python environments, running the baseline, and project-specific problems. Until 2026-12-06 the
tools lived in this repo, under `infra/`. [`docs/VALIDATION.md`](docs/VALIDATION.md) records what
was tested with that copy, from which ml-infra was extracted.

## Settings

- `mlinfra.yaml` (repo root, committed) holds the project's settings. `gpu config` prints them
  merged with the defaults.
- `infra/ml-infra` is the pinned ml-infra (a submodule; `ml_infra: infra/ml-infra`). Code sync
  leaves it out: instances get the tools from `gpu init`.
- `mlinfra.local.yaml` (git-ignored) holds personal overrides.
- `.syncignore` adds `/demonstration-*/` to the paths sync never copies.
- `infra/check.sh` is the project section of `gpu-check`. It runs a PyTorch3D CUDA op and checks
  the `python-feat` environment.

`project: in-hand-rotation` is the GCS prefix, so every run is under
`gs://dml-final-512920-mlinfra/in-hand-rotation/experiments/<RUN_ID>/`. Renaming it would hide
earlier runs from `ckpt`/`data`.

## What exists right now

| Thing | Where | State |
| --- | --- | --- |
| GitHub repo | `origin`: `git@github.com:tom1484/synesthesia.git`, private; `upstream`: the published in-hand-rotation code | collaborator `xzhu399-dotcom` (2026-12-06) |
| ml-infra | `git@github.com:tom1484/ml-infra.git`, private; submodule `infra/ml-infra` (URL `../ml-infra.git`, so it follows how `origin` was cloned) | collaborator `xzhu399-dotcom` invited with write access (2026-12-06; until they accept, the submodule won't clone for them) |
| Vast team | `synesthesia`; its API key at `~/.config/mlinfra/vast-synesthesia.key` (`vast.api_key_file`) | launches bill the team. $28.00 credit on 2026-12-06, no instances |
| GCP project and bucket | `dml-final-512920`; `gs://dml-final-512920-mlinfra` (US) | public access blocked |
| Instance service account | `mlinfra-instances`, key at `~/.config/mlinfra/in-hand-rotation-gcs-sa.json` | can read and write this bucket only |
| Isaac Gym | asset `isaacgym`: `gs://dml-final-512920-mlinfra/shared/isaacgym/` | uploaded, private |
| W&B | team `cchen3011-georgia-institute-of-technology`, project `dml-final` | key at `~/.config/mlinfra/wandb-key` |
| Docker image | `ghcr.io/tom1484/synesthesia-env:py38-cu121-8a9790f078a1`, pinned by digest in `infra/docker/IMAGE` | public |

The course project `ae8803-final` (repo `neural-astar`) shares the Vast team and the bucket by the
user's decision (2026-12-06). Its files are under `gs://dml-final-512920-mlinfra/ae8803-final/`.
Its instances show up in `gpu status` here as other `mlinfra:` instances on the team. Leave both
alone.

Live state: `gpu status` (instances), `vastai show user` (credit), and
`gcloud storage ls gs://dml-final-512920-mlinfra/in-hand-rotation/experiments/` (runs). Run IDs
that count as results are recorded in `knowledge/experiments/`.

## Collaborators

Follow "Collaborators" in ml-infra's `docs/GUIDE.md`, with this project's accounts:

| Service | This project |
| --- | --- |
| GitHub | `tom1484/synesthesia` and `tom1484/ml-infra` (the submodule; both private); clone with `git clone --recurse-submodules` |
| Vast.ai | team `synesthesia`; each person saves a team key at `~/.config/mlinfra/vast-synesthesia.key` |
| GCS | project `dml-final-512920`, bucket `gs://dml-final-512920-mlinfra` |
| W&B | team `cchen3011-georgia-institute-of-technology`, project `dml-final` |
| Image | `ghcr.io/tom1484/synesthesia-env` (public) |

Isaac Gym needs nothing extra: instances install it from the bucket. Each person accepts NVIDIA's
license at developer.nvidia.com/isaac-gym. A local copy is optional: `assets.isaacgym.local` points
at the owner's download, and a collaborator who has their own can point at it in
`mlinfra.local.yaml`.

A collaborator can install `gpu` from the submodule itself:
`uv tool install --editable infra/ml-infra`.

## Updating ml-infra

`infra/ml-infra` is pinned at one commit of `tom1484/ml-infra`. `gpu doctor` shows which one runs
("ml-infra: the pinned copy, infra/ml-infra @ <commit>").

- **After cloning or pulling:** `git submodule update --init` (a pull that moved the pin doesn't
  move the checkout by itself; `git config submodule.recurse true` makes it). Until then `gpu`
  warns that the submodule is empty, or `gpu doctor` notes a commit the project doesn't record.
- **Taking a newer ml-infra:** `git -C infra/ml-infra pull`, run `gpu doctor` (and launch, for
  changes to the instance tools), then commit `infra/ml-infra`.
- **Changing the tools:** change ml-infra in its own repo (`~/Git/ml-infra`, or inside the
  submodule), test there (`uv run pytest`, `tests/e2e/run.sh`), push, then take it as above.
  Never pin a commit that isn't pushed: everyone else's `git submodule update` would fail.
- **Trying an unpinned change here:** `MLINFRA_NO_PIN=1 gpu ...` runs your installed copy for one
  command; `ml_infra: null` in `mlinfra.local.yaml` does it until removed.

## Choosing an instance

Look at the CPU model in `gpu list`, not only the GPU. Isaac Gym runs a lot of Python on one core,
so the CPU often sets the speed. An RTX 3090 ran the x-axis teacher at 6,235 env-steps/s with a
2016 Xeon (`knowledge/experiments/R1 Privileged teacher.md`). Prefer recent desktop CPUs. The
x-axis teacher at the upstream 8192 envs peaks at 8.4 GB of GPU memory. The Baoding smoke run
(512 envs) uses about 3 GB.

## Running the baseline (in-hand-rotation)

| Task | Status | How |
| --- | --- | --- |
| Baoding teacher (state-based) | **works** | `infra/smoke/teacher_baoding_smoke.sh {CKPT_DIR}` |
| Baoding visual RL (camera sensors) | **works** (3-epoch test) | settings of `scripts/teacher_baoding_visrl.sh`, run headless |
| X-axis teacher (state-based) | **works** (after the contact fix below) | `infra/smoke/teacher_axis_smoke.sh {CKPT_DIR}` |

The smoke script is upstream `scripts/teacher_baoding.sh` with four changes: headless, 512 envs
instead of 8192, 50 epochs, and W&B off. Scale it with environment variables:

```bash
train --name baoding-4k --ckpt-auto 300 -- \
  env NUM_ENVS=4096 MINIBATCH=16384 MAX_ITERATIONS=2000 \
  infra/smoke/teacher_baoding_smoke.sh {CKPT_DIR}
```

`MINIBATCH` must divide 16 × `NUM_ENVS`. Extra Hydra overrides go after `{CKPT_DIR}`, for example
`seed=1`. `LAUNCHER` puts a command in front of `python`, for example a profiler:

```bash
pip install py-spy==0.4.0   # once per instance; not in the image
train --name prof -- env NUM_ENVS=8192 MINIBATCH=16384 MAX_ITERATIONS=20 \
  LAUNCHER='py-spy record --idle --threads --format raw --rate 50 --output {OUT_DIR}/artifacts/pyspy-raw.txt --' \
  infra/smoke/teacher_axis_smoke.sh {CKPT_DIR}
```

Other scripts in `infra/smoke/`:

- `teacher_bench.sh`: timing runs with upstream's settings.
- `sample_usage.py`: records CPU use per core and per thread, and GPU use, while a run trains.
- `eval_teacher_ckpt.sh`: evaluates one epoch of a teacher run, as a `queue` job.

**X-axis contact fix.** Upstream `scripts/teacher_axis.sh` crashed on its first step with
`shape '[-1, 49, 3]' is invalid for input of size 73728`. `isaacgymenvs/tasks/allegro_arm_morb_axis.py`
hard-codes 49 rigid bodies per environment. That's the Baoding count (47-link arm-hand plus two
balls); the axis task has one object, so 48. The task now reads contacts through
`padded_contact_forces()`, which zero-pads to 49 slots. Network input sizes are unchanged, and
Baoding is unaffected. Rationale: `knowledge/decisions/0003 Pad axis contact slots to 49.md`.

## Training curves on W&B

ml-infra copies the W&B key to instances and exports `WANDB_PROJECT=dml-final` and
`WANDB_ENTITY` (the team above). What logs:

- **`dml` stages** log to W&B whenever a key is installed (`wandb.mode=auto`). The W&B run is
  named after the run ID and grouped by experiment (`exp_id`). Its job type is the stage, and its
  config holds the full stage config plus the image, GPU and commit. The link is printed when the
  run starts and saved in `artifacts/wandb.json`. A resumed run continues the same W&B run.
  TensorBoard event files are still written to `checkpoints/<RUN>/tb/` and uploaded with the run.
  Per run: `wandb.mode=disabled|offline|online`, `wandb.project=...`, `wandb.tags=[...]`.
- **Upstream training** (`isaacgymenvs/train.py`, rl_games) logs when you add
  `wandb_activate=True wandb_project=$WANDB_PROJECT wandb_name={RUN_ID}` to its command. It mirrors
  its TensorBoard scalars to W&B. Without `wandb_project` its runs land in a project called
  `isaacgymenvs`. The smoke scripts set `wandb_activate=False`.
- **W&B's local files** go to `/workspace/outputs/<RUN>/wandb/` and are not uploaded to GCS. An
  offline run can be uploaded later with `wandb sync /workspace/outputs/<RUN>/wandb/offline-run-*`.

If W&B can't start (no network, key rejected), a `dml` run says so in its log and carries on with
TensorBoard only.

## The image and changing the environment

`infra/docker/` is the build context (`image` in `mlinfra.yaml`). The image has two Python
environments, both with CUDA 12.1:

| Environment | Path, command | Inputs | Locks |
| --- | --- | --- | --- |
| `rl`: Isaac Gym (Python 3.8, PyTorch 2.3.1, PyTorch3D 0.7.8) | `/opt/conda/envs/rl`, `python` (first on PATH) | `environment.yml`, `requirements.in` | `locks/` |
| `feat`: feature extraction (Python 3.11, PyTorch 2.5.1, transformers 4.46.3) | `/opt/conda/envs/feat`, `python-feat` | `feat-environment.yml`, `feat-requirements.in` | `locks-feat/` |

The feature environment runs frozen vision models (DINOv2, CLIP) that need a newer Python than
Isaac Gym allows. It is never on PATH; run it like any other command:
`train --name V5-extract -- python-feat -m dml.stages.extract exp=V5`. Hugging Face weights cache
under `HF_HOME=/workspace/pretrained/hf`. Isaac Gym itself is never in the image: ml-infra's
`isaacgym` recipe installs it at `gpu init` from the asset and builds gymtorch.

To add a Python package or change versions:

1. Edit the environment's inputs in `infra/docker/`.
2. `gpu image lock rl` or `gpu image lock feat` re-resolves that environment's lockfiles. Lock only
   the one you changed: re-locking moves its unpinned packages too.
3. `gpu image build --push` builds, pushes and records the new digest in `infra/docker/IMAGE`.
   Tags are `py38-cu121-<hash of the build inputs>`. The push needs a Docker login to ghcr.io:
   `gh auth token | docker login ghcr.io -u tom1484 --password-stdin`. Run it from a normal
   terminal. Docker keeps the login in the macOS keychain, which a non-interactive session (an
   agent's, or SSH) can't unlock, so the push fails there with `keychain cannot be accessed
   because the current session does not allow user interaction`.
4. Commit `infra/docker/` (lockfiles and `IMAGE`). New launches use the new image. Existing
   instances keep the old one until they're replaced.

The published image `py38-cu121-8a9790f078a1` was built when the build context was `infra/` and
it also contains the old copy of the instance tools in `/opt/mlinfra`. `gpu init` replaces them
with ml-infra's, so it needs no rebuild. ml-infra's end-to-end checks passed on it on 2026-12-06.
The Dockerfile was then moved to the `infra/docker/` context; that build reproduces every
environment layer from cache.

For a quick experiment, `pip install` on an instance works, but it's lost when the instance is
destroyed. Add it to the lockfiles if you want to keep it.

## Datasets and pretrained models

They live in GCS under `gs://dml-final-512920-mlinfra/in-hand-rotation/{datasets,pretrained}/` and
are cached on each instance's disk (`data push|pull|verify|ls NAME`, `--pretrained` for
`/workspace/pretrained/NAME`). To upload from your Mac instead:
`gcloud storage rsync -r <dir> gs://dml-final-512920-mlinfra/in-hand-rotation/datasets/NAME`.

## Troubleshooting (this project)

ml-infra's `docs/GUIDE.md` has the general table. In addition:

| Symptom | What to do |
| --- | --- |
| GCS says `HTTPError 403: ... not available in your location` | Google blocks the host's IP location (a Polish host on 2026-11-03). Isaac Gym installs from the bucket, so nothing works there: `gpu destroy <alias> -y` and rent in another location. |
| `import isaacgym` fails | `gpu init <alias>` reruns the recipe (safe to repeat); `gpu-check` shows the details. |
| A run ended without a traceback | `train` sets `PYTHONUNBUFFERED=1`; Python 3.8 otherwise loses a crash's traceback when Isaac Gym exits. Hydra writes nothing outside `train.log` (`hydra.run.dir: .`, `output_subdir: null`). |

## Known limitations

- **The cross teacher isn't validated.** It has one object like the axis task, so the contact fix
  applies to it too.
- **Vast hosts are run by third parties.** Treat anything on an instance as readable by the host.
  That's why the GCS key there can only access one bucket.

## Changes to research code made for this workflow

- `rl_games/algos_torch/torch_ext.py`: `safe_save` writes `<file>.tmp` and renames it, so
  uploaders never see a half-written checkpoint.
- `infra/smoke/teacher_baoding_smoke.sh`, `teacher_axis_smoke.sh`: scaled-down upstream scripts
  (headless, 512 envs, 50 epochs); `LAUNCHER` prefixes the `python` command.
- `isaacgymenvs/tasks/allegro_arm_morb_axis.py`: contacts go through `padded_contact_forces()`
  (the contact fix above).
- `.gitignore`: ignores `mlinfra.local.yaml` and training outputs.
