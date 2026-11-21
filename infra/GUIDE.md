# Using the GPU workflow

What this setup is, what exists right now, and how to work with it day to
day. For every command and flag, see [`README.md`](README.md). For what was
tested and the results, see [`docs/VALIDATION.md`](docs/VALIDATION.md).
Sharing with someone, or joining as a collaborator: see [Collaborators](#collaborators).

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
| GitHub repo | `origin`: `git@github.com:tom1484/synesthesia.git`, private; `upstream`: the published in-hand-rotation code | created 2026-11-02; no collaborators yet |
| `gpu` CLI | `infra/bin/gpu`, linked as `~/.local/bin/gpu` | on your PATH |
| Config | `infra/config.yaml` (git-ignored); shared values in `infra/config.example.yaml` | filled in |
| Vast team | for collaborators ([Collaborators](#collaborators)) | created by 2026-11-19 with $25 credit; the CLI's key acts on the team (`vastai show user`: `is_team: true`). `eval`, `r1b` and `trace` were rented on the personal account |
| Docker image | `ghcr.io/tom1484/synesthesia-env:py38-cu121-8a9790f078a1` | public; the digest is pinned in `infra/docker/IMAGE`. Has the feature-extraction environment and the W&B tools. `r1b` (2026-11-01) runs it |
| GCS bucket | `gs://dml-final-512920-mlinfra` (US) | public access blocked |
| Instance service account | `mlinfra-instances`, key at `~/.config/mlinfra/in-hand-rotation-gcs-sa.json` | can read and write this bucket only |
| Isaac Gym | `gs://dml-final-512920-mlinfra/shared/isaacgym/` | uploaded, private |
| Vast SSH key | `~/.ssh/vast_ed25519` | registered with Vast |
| W&B API key | `~/.config/mlinfra/wandb-key` (`wandb.key_file`) | created 2026-10-30; runs go to `cchen3011-georgia-institute-of-technology/dml-final` (a W&B team: the only one this key belongs to) |
| Instances `dev`, `r1` | RTX 3060 (`dev`), RTX 3090 with a slow Xeon (`r1`) | **destroyed** 2026-11-01; their GPUs had been rented by others while stopped |
| Instance `r1b` | RTX 3090 24 GB with an i7-13700K, Colorado, $0.258/hr while running; Vast ID 58616953; launched 2026-11-01 | **stopped** 2026-11-03 by its queue after R1 (`20261101-171330-R1-full`) finished (disk kept and billed). Later that day its GPU was rented by someone else, so `gpu start r1b` fails until it frees up |
| Instance `eval` | RTX 3060 12 GB with a Ryzen 5 3500, South Korea, $0.083/hr while running; Vast ID 59006067; launched 2026-11-03 | **stopped** 2026-11-03 by its queue after the R1 evaluation (disk kept and billed). On 2026-11-04 its GPU had been rented by someone else; the queued start was cancelled |
| Instance `trace` | RTX 3060 12 GB with an EPYC 7642, Quebec, $0.083/hr while running; Vast ID 59164494; launched 2026-11-04 | **stopped** 2026-11-04 after the R1 per-step diagnostic (disk kept and billed; `gpu start trace`) |
| Runs in GCS | `20261028-001342-baoding-smoke`, `20261028-003402-baoding-resume`, `20261028-000901-axis-smoke` (crashed, before the fix), `20261028-154826-axis-smoke`, `20261029-025350-D2p-collect-w0`, `20261029-030640-V5-extract`, `20261029-032748-V5-enc-vitt-s0`, `20261030-011801-V5-enc-vitt-s0`, `20261030-040609-V5-enc-vitt-s1`, `20261030-054453-V5-enc-vitt-s2`; `queue` tests `20261031-205315-queuetest-ok`, `20261031-205344-queuetest-fail`, `20261031-205717-queuetest-stop`; R1 timing `20261031-234741-R1-cost-n4096`, `20261031-235603-R1-cost-n8192`; R1 profiles and reset patch `20261101-050117-R1-prof-base`, `20261101-050454-R1-time-base`, `20261101-051242-R1-check-resets`, `20261101-051318-R1-prof-patch`, `20261101-051555-R1-time-patch`; R1 full run `20261101-171330-R1-full`; R1 evaluation `20261103-195519-R1-eval-s0`, `20261103-195701-R1-eval-s1`, `20261103-195844-R1-eval-s2`, `20261103-200029-R1-eval-stoch-s0`, `20261103-200214-R1-eval-norand-s0`, `20261103-200917-R1-eval-rotx180-s0`; R1 per-step diagnostic `20261104-214703-R1-trace-s0`, `20261104-214914-R1-trace-obsneg-s0`, `20261104-215125-R1-trace-obsrotx180-s0`, `20261104-215318-R1-trace-obswrap-s0`, `20261104-215336-R1-trace-rotx180-obsback-s0` | uploaded |

Check live state at any time:

```bash
gpu status                # your instances, status, price, ssh name
vastai show user          # Vast credit balance (look for "credit")
```

## Collaborators

The repository is private on GitHub. Collaborators train on the owner's Vast credit, upload to
the owner's bucket and log to the owner's W&B team, **each with their own logins and keys**.
Nobody hands over an API key. All shared settings are already in `infra/config.example.yaml`,
so a collaborator copies it unchanged.

| Service | Shared resource | How a collaborator gets in | What it lets them do |
| --- | --- | --- | --- |
| GitHub | `tom1484/synesthesia` (private) | added as a collaborator with Write | clone, push, open PRs |
| Vast.ai | a Vast **team** with its own credit | invited with the **member** role; makes their own team API key | rent, use, stop and destroy any team instance, on the team's credit; no billing or team settings |
| GCS | `gs://dml-final-512920-mlinfra` | `roles/storage.objectUser` on the bucket for their Google account | read, write and delete objects in this bucket only (soft delete keeps deleted objects 7 days) |
| GCS on instances | service account `mlinfra-instances` | `roles/iam.serviceAccountKeyAdmin` on that one account; `gpu gcs-setup --key-only` makes their own key | create keys for an account that can reach only this bucket. The role also lets them list and delete that account's keys, including the owner's |
| W&B | team `cchen3011-georgia-institute-of-technology`, project `dml-final` | invited to the team | log runs to the team's projects and edit them |
| Image | `ghcr.io/tom1484/synesthesia-env` | nothing: it is public | pull. Pushing a new image needs write access to the package (owner) |
| Isaac Gym | `gs://dml-final-512920-mlinfra/shared/isaacgym/` | nothing: instances install it with the GCS key | each person accepts NVIDIA's license at developer.nvidia.com/isaac-gym |

### Owner: set up sharing (once)

1. **GitHub:** the private repo exists (`origin`, `git@github.com:tom1484/synesthesia.git`). Push
   there before telling a collaborator to pull.
2. **Vast team:** in the console, open the context switcher (top left) and choose **Create
   Team**, name it (for example `synesthesia`) and transfer credit to it. The CLI equivalent is
   `vastai create team --team-name synesthesia --transfer-credit 20`.
   - A team is a separate account with its own balance. It doesn't convert your personal account.
   - Members can't see or add credit, so you keep the team funded. The credit you transfer caps
     what everyone can spend.
3. **Your own instances (optional):** move them to the team once `gpu status` shows no instance on
   your personal account. Today `r1b` is still there; switch after the R1 run ends and you destroy
   it.
   - In the console, switch to the team, then Keys → create an API key → `vastai set api-key <KEY>`
     in your terminal.
   - Creating the team also copies your personal API key into it, and that copy then acts on the
     team. Create a fresh team key anyway and delete the copy, so every key in the team is one you
     made on purpose and can revoke alone.
   - Check: `vastai show user --raw` shows `"is_team": true` and the team's credit.
   - From then on, `gpu launch` rents on the team's credit, and you see the collaborators'
     instances in the console.
   - Your `gpu` registry keeps listing instances by ID, so a personal-account instance would show
     as missing after the switch.
4. **W&B plan:** `dml-final` already lives in the team `cchen3011-georgia-institute-of-technology`.
   Look at its plan in the W&B settings.
   - The Free plan lists up to 5 seats but no team access controls.
   - If inviting is blocked, apply for the free Academic plan with your Georgia Tech email (up to
     100 seats, teams included).

### Owner: add a collaborator

Ask them for four things: their **GitHub username**, the **Google account email** they will use
with `gcloud`, the email of their **Vast account**, and the email of their **W&B account**. They
create the Vast and W&B accounts themselves; they need no credit or paid plan. Then:

```bash
EMAIL=their-google-account@example.com
SA=mlinfra-instances@dml-final-512920.iam.gserviceaccount.com

# 1. GitHub: Write access (or Settings → Collaborators → Add people)
gh api -X PUT repos/tom1484/synesthesia/collaborators/<GITHUB_USER> -f permission=push

# 2. GCS: objects in this bucket only, from their own machine
gcloud storage buckets add-iam-policy-binding gs://dml-final-512920-mlinfra \
  --member="user:$EMAIL" --role=roles/storage.objectUser

# 3. GCS on instances: let them make their own key for the bucket-only service account
gcloud iam service-accounts add-iam-policy-binding "$SA" --project=dml-final-512920 \
  --member="user:$EMAIL" --role=roles/iam.serviceAccountKeyAdmin
```

4. **Vast:** in the console, switch to the team → Members → Invite → their Vast email, role
   **member**.
5. **W&B:** in the team `cchen3011-georgia-institute-of-technology` → Members → invite their W&B
   email, role Member.
6. Tell them all four are done and point them to
   [Collaborator: join](#collaborator-join). Send no keys.
7. When they send the **key ID** that `gpu gcs-setup --key-only` printed, note it. You need it to
   revoke their instance key.

If a Vast **member** can't create an API key in the team (Vast's docs don't say whether the role
allows it), create one for them:

- Switch the console to the team → Keys → new key with only the **instance read**, **instance
  write**, **user read** and **misc** permissions.
- Send it through a password manager or another end-to-end encrypted channel, never through the
  repository, an issue or plain chat.
- Delete the key to revoke it.

### Owner: remove a collaborator

```bash
EMAIL=their-google-account@example.com
SA=mlinfra-instances@dml-final-512920.iam.gserviceaccount.com
gh api -X DELETE repos/tom1484/synesthesia/collaborators/<GITHUB_USER>
gcloud storage buckets remove-iam-policy-binding gs://dml-final-512920-mlinfra \
  --member="user:$EMAIL" --role=roles/storage.objectUser
gcloud iam service-accounts remove-iam-policy-binding "$SA" --project=dml-final-512920 \
  --member="user:$EMAIL" --role=roles/iam.serviceAccountKeyAdmin
gcloud iam service-accounts keys list --iam-account="$SA" --managed-by=user
gcloud iam service-accounts keys delete <THEIR_KEY_ID> --iam-account="$SA"
```

- **Your own key ID** is the one key to keep. Print it with:
  `python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.config/mlinfra/in-hand-rotation-gcs-sa.json")))["private_key_id"]')`
  - If you don't have their key ID, every other user-managed key in the list belongs to a
    collaborator.
  - If your own key was deleted, remove the local file and run `gpu gcs-setup` again, then
    `gpu init` on running instances.
- **Vast:** destroy or take over their team instances, then remove them under the team's
  Members. Delete any team key you made for them.
- **W&B:** remove them from the team. Their runs stay.
- **Instances they launched:** these still hold their copies of the keys until destroyed.

### Collaborator: join

**What you need from the owner.** Send the owner:

1. your GitHub username;
2. the Google account email you will use with `gcloud`;
3. the email of your Vast.ai account (create one at vast.ai; you need no credit, the team pays);
4. the email of your W&B account (create one at wandb.ai).

Then wait until the owner confirms four things:

- You were added to the GitHub repo.
- You were invited to the Vast team.
- Your Google account got the two GCS permissions.
- You were invited to the W&B team.

You don't get the owner's API keys or key files: you make your own below. The one exception is a
limited Vast team key, if Vast doesn't let your member role create one (step 5).

**Setup on your machine** (macOS; on Linux, adapt the paste in step 6):

1. **Accept the invites:** GitHub (email, or github.com/notifications), Vast (link in the email)
   and W&B (link in the email).
2. **Install the tools:**
   - [`uv`](https://docs.astral.sh/uv/)
   - the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install)
   - the Vast CLI: `uv tool install vastai`
   - `rsync` and `ssh`
3. **Get the code and config:**
   ```bash
   git clone git@github.com:tom1484/synesthesia.git && cd synesthesia
   ln -s "$PWD/infra/bin/gpu" ~/.local/bin/gpu
   cp infra/config.example.yaml infra/config.yaml   # no edits needed
   ```
4. **GCS:** run `gcloud auth login` with the Google account you gave the owner, then
   `gpu gcs-setup --key-only`.
   - It writes your own key to `~/.config/mlinfra/in-hand-rotation-gcs-sa.json` and prints its
     key ID.
   - Send that ID to the owner. It's not secret, and the owner uses it to revoke your access
     later.
5. **Vast:**
   1. **SSH key, on your personal account first:** in the console, staying in your personal
      context, go to Keys and copy your API key. Run `vastai set api-key <PERSONAL_KEY>`, then
      `gpu setup-ssh`. Vast applies the SSH keys of your personal account to team instances.
   2. **Team key:** switch the console to the team (context switcher, top left) → Keys → create an
      API key. Run `vastai set api-key <TEAM_KEY>`.
      - If the console doesn't let you create a key, ask the owner for a limited team key.
      - Check with `vastai show instances`: it lists the team's instances, and `gpu launch` now
        rents on the team's credit.
6. **W&B:** copy your key from wandb.ai/authorize, then save it with
   `(umask 077; pbpaste > ~/.config/mlinfra/wandb-key)`. The file holds one line, mode 600.
7. **Isaac Gym:** register at developer.nvidia.com/isaac-gym and accept NVIDIA's license. You
   don't download it: instances install it from the bucket.
8. **First instance:** `gpu launch <alias>`, using an alias with your initials (for example
   `ab-dev`), since the team's instances are shared.
   - `gpu ssh <alias> gpu-check` should print the bucket prefix as `reachable`.
   - For W&B, it should print `key accepted` and runs going to
     `cchen3011-georgia-institute-of-technology/dml-final`.
   - Then follow [A typical session](#a-typical-session).

**Working together**

- **Code goes through GitHub.** Commit in your clone, `git push`, and `git pull` the others' work.
  An instance only has the code that its launcher synced from their own clone (`gpu sync-up`).
- **`gpu status` lists only instances launched from your machine.** It warns about other team
  instances; those are probably a teammate's. Don't stop or destroy them.
- **Everyone's runs share one place.** They go to the same GCS prefix and W&B project. Run IDs
  start with a timestamp, and W&B records who ran each one.
- **Image changes go through the owner.** `gpu image build --push` needs write access to the image
  package.
- **What lands on Vast hosts:** your GCS key and W&B key are copied to every instance you launch,
  where the host can read them. That's why the GCS key reaches only this bucket. If a host looks
  suspect, tell the owner and rotate your W&B key.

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
  - It doesn't wait for such a run's last upload, though. `train --ckpt-auto SECS` uploads once more
    when the run ends, but only at its next interval, so a run that ended shortly before the queue
    can lose it. Run `ckpt push RUN` first, or put the run in the queue (seen 2026-11-04).
  - For a single run, queue one job.
- **Ending a `--stop-instance` queue early but keeping the instance:** end the queue's own session
  first (`tmux kill-session -t =queue-<NAME>`), then `train stop RUN` and `ckpt auto RUN --stop`
  and `ckpt push RUN`, which the queue would have done. The queue reads its options once, at start,
  so they can't be changed while it runs. The run's own session is separate and keeps going.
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
| GCS says `HTTPError 403: ... not available in your location` | Google blocks the host's IP location (a Polish host on 2026-11-03, where even ipinfo.io answered 403). Nothing works without GCS, Isaac Gym's install included; `gpu launch` warns at the end. `gpu destroy <alias> -y` and rent in another location. |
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
