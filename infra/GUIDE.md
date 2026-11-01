# Using the GPU workflow

What this setup is, what exists right now, and how to work with it day to
day. For every command and flag, see [`README.md`](README.md). For what was
tested and the results, see [`docs/VALIDATION.md`](docs/VALIDATION.md).

## The idea in one picture

```
 Your Mac (source of truth)                Vast.ai instance (disposable)
 ┌──────────────────────────────┐          ┌──────────────────────────────────┐
 │ git repo  ~/Workspace/        │ sync-up  │ /workspace/project   your code    │
 │   synesthesia                 │ ───────> │                                   │
 │                               │ <─────── │ train ... (tmux)  ──> checkpoints │
 │ gpu CLI   (infra/bin/gpu)     │ sync-down│ ckpt / data / gpu-check           │
 │ config    infra/config.yaml   │          │ image: Python 3.8, PyTorch 2.3.1, │
 │ VS Code ── Remote-SSH ────────┼────────> │ CUDA 12.1, PyTorch3D, Isaac Gym*  │
 └──────────────────────────────┘          └───────────────┬──────────────────┘
                                                            │ ckpt push / auto
                                                            │ data pull
                                            ┌───────────────▼──────────────────┐
                                            │ GCS  gs://dml-final-512920-mlinfra│
                                            │   in-hand-rotation/experiments/   │
                                            │   in-hand-rotation/datasets/      │
                                            │   shared/isaacgym/ (private)      │
                                            └──────────────────────────────────┘
 * Isaac Gym is not in the image. Each instance installs it from your private bucket.
```

Three rules hold everything together:

1. **Your local git repo is the source of truth for code.** Instances get a
   copy via `gpu sync-up`. Edits made on an instance come back only when you
   run `gpu sync-down`. Nothing syncs automatically.
2. **GCS is the source of truth for results.** Checkpoints, logs and run
   metadata go to the bucket. An instance can be destroyed whenever its runs
   are uploaded.
3. **Instances are disposable.** Anything you need is in git (code) or GCS
   (results). A new instance takes about 6 minutes from `gpu launch` to
   ready-to-train.

## What exists right now

| Thing | Where | State |
| --- | --- | --- |
| `gpu` CLI | `infra/bin/gpu`, linked as `~/.local/bin/gpu` | on your PATH |
| Config | `infra/config.yaml` (git-ignored) | filled in |
| Docker image | `ghcr.io/tom1484/synesthesia-env:py38-cu121-8a9790f078a1` | public; the digest is pinned in `infra/docker/IMAGE`. Has the feature-extraction environment and the W&B tools. `dev` runs the previous image (`63236f48550d`), with the feature environment installed by hand; `r1` (2026-10-31) is the first instance launched with this one, `r1b` (2026-11-01) the second |
| GCS bucket | `gs://dml-final-512920-mlinfra` (US) | public access blocked |
| Instance service account | `mlinfra-instances`, key at `~/.config/mlinfra/in-hand-rotation-gcs-sa.json` | can read and write this bucket only |
| Isaac Gym | `gs://dml-final-512920-mlinfra/shared/isaacgym/` | uploaded, private |
| Vast SSH key | `~/.ssh/vast_ed25519` | registered with Vast |
| W&B API key | `~/.config/mlinfra/wandb-key` (`wandb.key_file`) | created 2026-10-30; runs go to `cchen3011-georgia-institute-of-technology/dml-final` |
| Instance `dev` | RTX 3060 12 GB, US, $0.087/hr while running | **stopped** 2026-10-31 (disk kept and billed; `gpu start dev`). Its GPU was rented by someone else on 2026-10-31 |
| Instance `r1` | RTX 3090 24 GB with a slow Xeon E5-2683 v4, Hungary, $0.217/hr while running; Vast ID 58591029; launched 2026-10-31 with the pinned image | **stopped** 2026-11-01 by its own queue (disk kept and billed; `gpu start r1`). Its GPU was rented by someone else on 2026-11-01 |
| Instance `r1b` | RTX 3090 24 GB with an i7-13700K, Colorado, $0.258/hr while running; Vast ID 58616953; launched 2026-11-01 with `-y`, so three instances are registered (one over `limits.max_instances`) | **stopped** 2026-11-01 by its own queue (disk kept and billed; `gpu start r1b`) |
| Runs in GCS | `20261028-001342-baoding-smoke`, `20261028-003402-baoding-resume`, `20261028-000901-axis-smoke` (crashed, before the fix), `20261028-154826-axis-smoke`, `20261029-025350-D2p-collect-w0`, `20261029-030640-V5-extract`, `20261029-032748-V5-enc-vitt-s0`, `20261030-011801-V5-enc-vitt-s0`, `20261030-040609-V5-enc-vitt-s1`, `20261030-054453-V5-enc-vitt-s2`; `queue` tests `20261031-205315-queuetest-ok`, `20261031-205344-queuetest-fail`, `20261031-205717-queuetest-stop`; R1 timing `20261031-234741-R1-cost-n4096`, `20261031-235603-R1-cost-n8192`; R1 profiles and reset patch `20261101-050117-R1-prof-base`, `20261101-050454-R1-time-base`, `20261101-051242-R1-check-resets`, `20261101-051318-R1-prof-patch`, `20261101-051555-R1-time-patch` | uploaded |

Check live state at any time:

```bash
gpu status                # your instances, status, price, ssh name
vastai show user          # Vast credit balance (look for "credit")
```

## A typical session

### 1. Get a GPU

```bash
gpu list                         # cheapest offers that match infra/config.yaml
gpu launch dev                   # rents the cheapest one (asks you to confirm the price)
gpu launch exp2 --offer 51634232 # or a specific offer from `gpu list`
```

`gpu list` shows prices that already include the 60 GB disk. Offers come
and go within minutes. If you get `offer ... is not available`, run
`gpu list` again.

Look at the CPU MODEL column too. Isaac Gym runs a lot of Python on one
CPU core per step, so the host CPU matters as much as the GPU. The same
RTX 3090 ran the x-axis teacher at 6,235 env-steps/s with a 2016 Xeon
E5-2683 v4 and 15,627 with an i7-13700K (before the reset patch in
`knowledge/experiments/R1 Privileged teacher.md`). Prefer recent desktop
CPUs (Core i7/i9 12th gen or later, Ryzen 5000 or later) over old Xeons
and EPYCs.

`gpu launch` does the whole setup:

- rents the instance with the pinned image
- adds `gpu-<alias>` to your SSH config
- copies the instance tools and the GCS key
- installs Isaac Gym from the bucket and builds gymtorch
- copies your code over if the instance is empty

When it prints `ready`, the instance is usable.

Limits from `infra/config.yaml`: at most `max_instances: 2` registered
instances and `max_price: 0.60` $/hr per instance.

### 2. Work on code

**Option A: edit locally (the default).** Edit in your local repo as usual,
then:

```bash
gpu sync-up dev -n        # preview what would be copied
gpu sync-up dev           # copy local changes to the instance
```

**Option B: edit on the instance with VS Code.**

```bash
gpu code dev              # opens /workspace/project over Remote-SSH
# ...edit there...
gpu sync-down dev -n      # preview what comes back
gpu sync-down dev         # bring the edits home, then commit them locally with git
```

You can mix both. Sync compares content (SHA-256), never timestamps, and it
remembers what both sides had after the last sync. So it knows who changed
what:

| Situation | What `sync-up` does |
| --- | --- |
| changed only locally | copies it |
| changed only on the instance | leaves it alone and tells you to `sync-down` |
| changed on **both** sides | **conflict**: copies nothing until you decide |
| deleted locally | reports it; deletes on the instance only with `--delete` |

`sync-down` works the same way in the other direction.

Resolving a conflict:

```bash
gpu diff dev path/to/file.py                 # see both versions
gpu sync-down dev --force --only path/to/file.py   # keep the instance's version, or
gpu sync-up   dev --force --only path/to/file.py   # keep the local version
```

Never synced, in either direction: `.git`, `/runs/`, `/outputs/`, `/wandb/`,
`*.pth`/`*.pt`/`*.ckpt`, caches, `demonstration-*/`, and credential-like files
(`*.pem`, `*.key`, `.env`, `infra/config.yaml`). Add your own patterns to a
`.syncignore` file at the repo root.

To commit on the instance itself, see "Remote git commits" in the README
(`gpu git-push dev`).

### 3. Train

Always start training through `train` on the instance. It runs the command in
tmux, so closing your laptop, SSH or VS Code doesn't stop it. It also records
everything needed to reproduce the run.

```bash
gpu ssh dev
cd /workspace/project
train --name baoding --ckpt-auto 300 -- infra/smoke/teacher_baoding_smoke.sh {CKPT_DIR}
```

What happens:

- The run gets an ID like `20261028-001342-baoding`.
- `{CKPT_DIR}` becomes `/workspace/checkpoints/<RUN>`, where checkpoints are written.
- Logs go to `/workspace/outputs/<RUN>/logs/train.log`.
- `metadata/` records:
  - the exact command
  - the GPU and driver
  - the image digest
  - the git commit and dirty flag at your last sync
  - a tarball of the source as it was
  - the exit code when the run ends
- `--ckpt-auto 300` uploads to GCS every 5 minutes, and once more after the
  run ends.

Watch and control it:

```bash
train ls                              # runs on this instance: running / finished
train attach                          # watch live output (latest run); detach with Ctrl-b then d
tail -f /workspace/outputs/<RUN>/logs/train.log
train stop [RUN]                      # sends Ctrl-C to the run
ckpt status                           # last upload per run, and files left for the next one
nvidia-smi
```

Don't press Ctrl-C while attached unless you mean to stop training.

TensorBoard, from your Mac:

```bash
gpu ssh dev 'tmux new -d -s tb "tensorboard --logdir /workspace/checkpoints --host 127.0.0.1 --port 6006"'
gpu tunnel dev 6006                   # then open http://localhost:6006 (Ctrl-C ends the tunnel)
```

Or in the browser, without a tunnel: with a W&B key installed, runs also log to wandb.ai
(see [Training curves on W&B](#training-curves-on-wb)).

#### Several runs in a row, then stop

`queue` runs jobs one after another, each through `train`, and can stop the
instance itself when the last one is done. Nothing has to watch from your Mac:

```bash
cat > /workspace/runtime/v5-seeds.jobs <<'EOF'
# run name, then the command, as for train --name NAME -- CMD
V5-enc-vitt-s1 python -m dml.stages.train_encoder exp=V5 seed=1
V5-enc-vitt-s2 python -m dml.stages.train_encoder exp=V5 seed=2
EOF
queue --name v5-seeds --ckpt-auto 600 --stop-instance /workspace/runtime/v5-seeds.jobs
queue ls                              # queues: running / done / died, with run ids and exit codes
queue attach                          # watch the latest queue; detach with Ctrl-b then d
```

- When a job ends, the queue uploads it once more, then starts the next. A failed
  job doesn't stop the queue.
- **`--stop-instance`** stops the instance (disk kept, like `gpu stop`) after
  the last upload, whatever the exit codes.
  - It uses the API key Vast gives every instance, so it works on Vast only.
  - It checks that key before the first job starts.
  - It doesn't stop while a run outside the queue is still training; the log says so.
  - For a single run, queue one job.
- Everything is recorded in `/workspace/runtime/queues/<NAME>/`: `log`; `runs.tsv`
  (run ID, exit code, upload result); `stop` (when the stop was requested, or why not).

### 4. Get results

Checkpoints are in GCS once `ckpt status` shows `ok` with nothing left for
the next upload. While a run is training, uploads skip files modified in the
last 30 s, because they may still be being written; they go up with the next
upload. Once the run has ended, `ckpt push` uploads everything immediately.

```bash
# on any instance, including a brand-new one
ckpt ls                               # runs in GCS
ckpt ls <RUN>                         # files of one run
ckpt pull <RUN>                       # download into /workspace/checkpoints/<RUN>

# on your Mac (runs/ is git-ignored and never synced)
gcloud storage ls gs://dml-final-512920-mlinfra/in-hand-rotation/experiments/
gcloud storage cp -r gs://dml-final-512920-mlinfra/in-hand-rotation/experiments/<RUN> runs/
```

GCS layout for each run:

```
gs://dml-final-512920-mlinfra/in-hand-rotation/experiments/<RUN>/
  checkpoints/   the *.pth files (rl_games: <name>/<prefix>/nn/*.pth, summaries/)
  logs/          train.log
  metadata/      run.json, exit.json, nvidia-smi.txt, source.tar.gz, sync-state.json
```

Uploads never delete anything in GCS.

**Resume on a fresh instance** (tested: epoch 50 to 60 on a different machine):

```bash
ckpt pull <RUN>
train --name resume --ckpt-auto 300 -- env MAX_ITERATIONS=100 \
  infra/smoke/teacher_baoding_smoke.sh {CKPT_DIR} \
  checkpoint=/workspace/checkpoints/<RUN>/<...>/nn/<file>.pth
```

The epoch counter continues from the checkpoint, so `MAX_ITERATIONS` is the
*total* number of epochs, not the number of additional epochs.

### 5. Finish

| Command | What it means | Cost afterwards |
| --- | --- | --- |
| `gpu stop dev` | pause; the disk is kept | disk only (about $0.03/hr for 60 GB) |
| `gpu start dev` | resume a stopped instance | full price again |
| `gpu destroy dev` | delete the instance and its disk | nothing |

- **`gpu stop`:** while stopped, someone else can rent that GPU, and then
  `gpu start` fails until it frees up. Stopping is good for short breaks.
- **Stopping when training ends:** start the runs with `queue --stop-instance`
  (see [Several runs in a row, then stop](#several-runs-in-a-row-then-stop)). A
  watcher on your Mac ends when the Mac sleeps or the session closes.
- **`gpu destroy`:** you type the alias to confirm. Use it when you're done;
  everything worth keeping is in git and GCS.

Before stopping or destroying, the CLI checks for:

- code edited on the instance but not synced down
- training still running
- checkpoints not yet uploaded

It warns about each one before going ahead.

## Running the baseline (in-hand-rotation)

| Task | Status | How |
| --- | --- | --- |
| Baoding teacher (state-based) | **works** | `infra/smoke/teacher_baoding_smoke.sh {CKPT_DIR}` |
| Baoding visual RL (camera sensors) | **works** (3-epoch test) | settings of `scripts/teacher_baoding_visrl.sh`, run headless |
| X-axis teacher (state-based) | **works** (after the contact fix below) | `infra/smoke/teacher_axis_smoke.sh {CKPT_DIR}` |

The smoke script is upstream `scripts/teacher_baoding.sh` with four changes:
headless, 512 envs instead of 8192, 50 epochs, and W&B off. Scale it with
environment variables:

```bash
train --name baoding-4k --ckpt-auto 300 -- \
  env NUM_ENVS=4096 MINIBATCH=16384 MAX_ITERATIONS=2000 \
  infra/smoke/teacher_baoding_smoke.sh {CKPT_DIR}
```

`MINIBATCH` must divide 16 × `NUM_ENVS`. The x-axis teacher at the upstream
8192 envs peaks at 8.4 GB of GPU memory. Extra Hydra overrides go after
`{CKPT_DIR}`, for example `seed=1`. `LAUNCHER` puts a command in front of
`python`, for example a profiler:

```bash
pip install py-spy==0.4.0   # once per instance; not in the image
train --name prof -- env NUM_ENVS=8192 MINIBATCH=16384 MAX_ITERATIONS=20 \
  LAUNCHER='py-spy record --idle --threads --format raw --rate 50 --output {OUT_DIR}/artifacts/pyspy-raw.txt --' \
  infra/smoke/teacher_axis_smoke.sh {CKPT_DIR}
```

**X-axis contact fix.** Upstream `scripts/teacher_axis.sh` crashed on its
first step with `shape '[-1, 49, 3]' is invalid for input of size 73728`.
`isaacgymenvs/tasks/allegro_arm_morb_axis.py` hard-codes 49 rigid bodies per
environment. That's the Baoding count (47-link arm-hand plus two balls); the
axis task has one object, so 48. The task now reads contacts through
`padded_contact_forces()`, which zero-pads to 49 slots. Network input sizes
are unchanged, and Baoding is unaffected. Rationale: `knowledge/decisions/0003 Pad axis contact slots to 49.md`.

**W&B** is off in the smoke scripts (`wandb_activate=False`). For upstream runs
that should log, see [Training curves on W&B](#training-curves-on-wb).

## Training curves on W&B

Setup, once:

1. Create an API key (W&B: User settings → API keys → New key) and copy it from the dialog
   that shows it: W&B shows the full key only once. Save it to the file that `wandb.key_file`
   names in `infra/config.yaml` (`~/.config/mlinfra/wandb-key`), on one line, mode 600:
   `(umask 077; pbpaste > ~/.config/mlinfra/wandb-key)`.
2. Optional: set `wandb.entity` (a team; default: the key's own user) in the same file. Runs go
   to the W&B project `wandb.project`, `dml-final` (if null, the infra `project` name).
3. Run `gpu init <alias>` on instances that are already running; `gpu launch` and `gpu start`
   do it themselves. On the instance, `gpu-check` should then print `key accepted` and where
   runs go.

What logs:

- **`dml` stages** (so far `train_encoder`) log to W&B whenever a key is installed
  (`wandb.mode=auto`). The W&B run is named after the run ID and grouped by experiment
  (`exp_id`). Its job type is the stage, and its config holds the full stage config plus the
  image, GPU and commit. The link is printed when the run starts and saved in
  `artifacts/wandb.json`. A resumed run continues the same W&B run. TensorBoard event files are
  still written to `checkpoints/<RUN>/tb/` and uploaded with the run. Per run:
  `wandb.mode=disabled|offline|online`, `wandb.project=...`, `wandb.tags=[...]`.
- **Upstream training** (`isaacgymenvs/train.py`, rl_games) logs when you add
  `wandb_activate=True wandb_project=$WANDB_PROJECT wandb_name={RUN_ID}` to its command. It
  mirrors its TensorBoard scalars to W&B. Without `wandb_project` its runs land in a project
  called `isaacgymenvs`.
- **W&B's local files** go to `/workspace/outputs/<RUN>/wandb/` and are not uploaded to GCS.
  An offline run can be uploaded later with
  `wandb sync /workspace/outputs/<RUN>/wandb/offline-run-*`.

If W&B can't start (no network, key rejected), a `dml` run says so in its log and carries on
with TensorBoard only. The key is readable by Vast hosts, like everything on an instance
(see Credentials in the README).

## Datasets and pretrained models

Datasets live in GCS and are cached on each instance's local disk:

```bash
data push NAME            # /workspace/datasets/NAME -> GCS (explicit only)
data pull NAME            # GCS -> /workspace/datasets/NAME, then verify
data verify NAME          # exit code 0 if the local copy matches GCS
data ls
# add --pretrained to any of these for /workspace/pretrained/NAME instead
```

To upload from your Mac instead:
`gcloud storage rsync -r <dir> gs://dml-final-512920-mlinfra/in-hand-rotation/datasets/NAME`.

## Where things live

Your Mac:

```
infra/config.yaml                        settings (git-ignored)
infra/docker/IMAGE                       the image digest instances use (committed)
.mlinfra/instances.json                  registry of your instances (git-ignored)
.mlinfra/sync/<alias>.json               what both sides agreed on at the last sync
~/.ssh/config.d/mlinfra.conf             ssh hosts gpu-<alias> (included from ~/.ssh/config)
~/.ssh/vast_ed25519                      ssh key for Vast instances
~/.config/mlinfra/in-hand-rotation-gcs-sa.json   GCS key copied to instances
```

Every instance:

```
/workspace/project        your code (synced)
/workspace/checkpoints    per-run checkpoints      -> GCS experiments/<RUN>/checkpoints
/workspace/outputs        per-run logs, metadata   -> GCS experiments/<RUN>/{logs,metadata}
/workspace/datasets       dataset cache            <- GCS datasets/
/workspace/pretrained     model cache              <- GCS pretrained/
/workspace/runtime        instance state (secrets/, status/, boot.log)
/opt/mlinfra/bin          train, ckpt, data, gpu-check, ws-init
/opt/isaacgym             Isaac Gym, installed at init
```

`ssh gpu-dev`, `rsync … gpu-dev:…` and VS Code's host list all work
directly, because `gpu-dev` is a normal SSH host.

## Costs

- An RTX 3060 12 GB costs about **$0.06–0.09/hr**, including the 60 GB disk.
  `gpu list` shows the real total.
- A stopped instance still costs about $0.03/hr for its disk. A destroyed
  one costs nothing.
- GCS: $0.026 per GB-month in the US multi-region. Checkpoints are about 7 MB each.
- Testing so far cost about $0.15. Vast credit was $24.93 afterwards.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| `offer N is not available` | Someone else rented it. Run `gpu list` again and pick another. |
| `gpu launch` times out with `status=loading` | The host is still pulling the image (normally a few minutes). One host stalled for 25 minutes on 2026-11-01. The instance is still registered and billing: `gpu destroy <alias> -y` and launch on another offer. |
| `gpu start` hangs or fails | The GPU was taken while stopped (`vastai start instance <ID>` says "Required resources are currently unavailable, state change queued"). Vast then starts the instance by itself whenever the GPU frees up, possibly hours later and unwatched, so cancel that with `vastai stop instance <ID>`. Then wait and retry, or `gpu launch` another instance. |
| Run ended unexpectedly | Check `train ls`, `metadata/exit.json` and the end of `logs/train.log`; the traceback is there. |
| `import isaacgym` fails, or tools seem old | `gpu init <alias>` re-pushes tools and the key and reruns Isaac Gym setup (safe to repeat). |
| Something looks wrong with the GPU or GCS | `gpu ssh <alias> gpu-check` |
| `gpu status` warns about an instance "not in the registry" | A Vast instance labelled `mlinfra:` that the CLI doesn't track; it is still billing. Destroy it with `vastai destroy instance <ID> -y`. |
| "Welcome to vast.ai…" on every ssh | Vast's login banner. Harmless. |
| Sync refuses with conflicts | Expected safety stop. Use `gpu diff`, then `--force --only <path>` in the direction you want. |

## Known limitations

- **The SkyPilot backend is turned off.** Its Vast support (SkyPilot 0.14.1) can
  rent a different GPU at any price; in testing it rented a $1.11/hr card for an
  RTX 3090 request. All launches go through the Vast CLI, which filters
  correctly. Details are in the README's Known issues.
- **The cross teacher isn't validated.** It hasn't been tried. It has one
  object like the axis task, so the contact fix applies to it too.
- **Vast hosts are run by third parties.** Treat anything on an instance as
  readable by the host. That's why the GCS key there can only access one bucket.
  - Vast itself also puts an API key in every instance (`CONTAINER_API_KEY` in
    the main process, and `/root/.vast_api_key`). `queue --stop-instance` uses it.
  - Your account key never goes to an instance.
  - Vast doesn't document what the per-instance key may do. So far it has only been used to read
    and stop its own instance.

## Changing the environment

The image has two Python environments:

- **The Isaac Gym one** (Python 3.8, on PATH as `python`), for everything that touches the simulator
  and for training.
- **A feature-extraction one** (Python 3.11 with transformers, called as `python-feat`), for frozen
  vision models such as DINOv2 and CLIP. Run it like any other command:
  `train --name V5-extract -- python-feat -m dml.stages.extract exp=V5`.

To add a Python package or change versions:

1. Edit the environment's inputs: `infra/docker/environment.yml` / `requirements.in` (Isaac Gym), or
   `feat-environment.yml` / `feat-requirements.in` (feature extraction).
2. Run `infra/docker/lock.sh rl` or `infra/docker/lock.sh feat` to re-resolve that environment's
   lockfiles. Lock only the one you changed; re-locking moves its unpinned packages too.
3. Run `gpu image build --push`, which builds, pushes and records the new digest. The push needs a
   Docker login to ghcr.io: `gh auth token | docker login ghcr.io -u tom1484 --password-stdin`.
   Run it from a normal terminal. Docker keeps the login in the macOS keychain, which a
   non-interactive session (an agent's, or SSH) can't unlock, so the push fails there with
   `keychain cannot be accessed because the current session does not allow user interaction`.
4. Commit `infra/docker/` (lockfiles and `IMAGE`). New launches use the new
   image. Existing instances keep the old one until they're replaced.

For a quick experiment, `pip install` on an instance works, but it's lost when
the instance is destroyed. Add it to the lockfiles if you want to keep it.
