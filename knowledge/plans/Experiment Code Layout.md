# Experiment Code Layout

Status: **skeleton implemented** (2026-10-29). Built and run so far:
- paths, data formats and splits;
- the image recorder and `collect`;
- `extract` with the DINOv2 and CLIP teachers;
- the ViT student with Theia translators, and `train_encoder`;
- CPU tests.

Built since: `evaluate` (2026-11-03); on 2026-11-20 the policy camera and colors, `camera_cost`, paired
data, the depth-policy loader, the RGB policy and `train_policy`, `probe`, Depth Anything, and the upstream
wrappers (`dml/wrappers/`). Only the camera has run on a GPU so far ([[project/Current State]]). The report
is still a stub. The code is the
authority on details; this note keeps the conventions. Revised on 2026-11-19 for [[project/Paper Plan]]
([[decisions/0009 Plan follows the paper plan]]). Rationale and rejected alternatives:
[[decisions/0001 Experiment code organization]]. Steps and names: [[experiments/Experiment Plan]].
Infra contract this plan depends on: [[architecture/modules/Infra Contract]].

This plan defines where experiment code lives, how stages hand work to each other, and where every
output goes. It fixes conventions, not implementations; each stage gets its own implementation plan
when work on it starts.

## Principles

1. **Upstream stays where it is.** `isaacgymenvs/`, `rl_games/`, `distillation/`, `scripts/` and
   `assets/` are patched only for things that cannot live outside them:
   - the axis contact-count fix (done);
   - the RGB policy camera, 224 × 224 at the depth camera's pose, with fixed realistic colors
     ([[decisions/0010 RGB camera at the depth camera's pose]]);
   - choosing which objects of set `C` each environment gets, for the object split and per-object
     evaluation.

   Each patch carries a `# dml:` comment and is listed in
   [[architecture/modules/Upstream Task and Distillation]].
2. **One new package, `dml/`, holds all new research code.**
3. **Only `dml/sim/` touches the simulator.** It is the one subpackage that imports `isaacgym` (which
   must be imported before `torch`) or `isaacgymenvs.tasks`. Everything else is plain PyTorch and NumPy,
   so offline stages and tests run on CPU without Isaac Gym. A test enforces this.
4. **Stages hand work over only through named, immutable artifacts:** datasets in
   `/workspace/datasets/<name>`, frozen models in `/workspace/pretrained/<name>`, and run outputs in the
   infra's per-run directories. A stage never reads another run's local directory by path.
5. **Every real run is launched through infra `train`.** It gives the run ID, tmux, metadata, source
   snapshot and GCS upload. Local debugging runs go to the git-ignored, never-synced `./runs/`.
6. **One config system.** We use Hydra, as upstream does. Each experiment condition is a config file.
7. **Two Python environments, one package.** Everything next to Isaac Gym (recording, encoder and
   policy training, evaluation) runs in the image's Python 3.8 / PyTorch 2.3.1 environment
   with no added packages; the student ViT is our own code for that reason. Foundation-model teachers
   run only in `extract`, in the Python 3.11 environment `python-feat`
   ([[decisions/0006 Teachers run in a separate Python 3.11 environment]]). All of `dml` stays
   importable under both; the tests run under both.

## Repository layout

```
synesthesia/
├── isaacgymenvs/ rl_games/ distillation/ assets/ scripts/   upstream (minimal, marked patches)
├── infra/                       GPU workflow: image, smoke scripts (tools: ml-infra, mlinfra.yaml)
├── dml/
│   ├── __init__.py
│   ├── paths.py                 the only place that knows /workspace/* and MLINFRA_* env vars
│   ├── tracking.py              training curves: TensorBoard always, W&B with a key     (built)
│   ├── data/
│   │   ├── schema.py            field names, dtypes, shapes, units of a recording step
│   │   ├── shards.py            sharded writer/reader + MANIFEST.json
│   │   ├── splits.py            object/trajectory splits -> splits.json
│   │   └── datasets.py          torch Datasets over recordings + feature caches
│   ├── sim/                     ONLY isaacgym-dependent code
│   │   ├── env.py               composes upstream's Hydra config, builds the task       (built)
│   │   ├── driver.py            runs an rl_games checkpoint (the privileged teacher)    (built)
│   │   ├── cameras.py           RGB rigs; random look-at views; policy camera at the depth pose
│   │   │                        (adopted from upstream's camera loop), fixed colors, shifts (built)
│   │   ├── depth_policy.py      runs the depth policy, reads its 3D summary              (built)
│   │   ├── record.py            pretraining-image recorder                              (built)
│   │   └── evaluate.py          the paper's protocol -> metrics + episodes.jsonl        (built)
│   ├── teachers/                frozen teachers; feature-extraction environment only
│   │   ├── base.py              same 224x224 input for every teacher, own mean/std only (built)
│   │   ├── dinov2.py, clip.py                                                           (built)
│   │   └── depth_anything.py    head features pooled to the patch grid                   (built)
│   ├── encoders/
│   │   ├── vit.py               ViT-Tiny/Small, HF-ViT architecture and init, uint8 in  (built)
│   │   ├── translators.py       Theia light-conv heads                                  (built)
│   │   ├── student.py           encoder + translators (Theia's RobotVisionFM)           (built)
│   │   └── (policies/rgb.py)    patch features -> 256-d compression                      (built)
│   ├── policies/rgb.py          the RGB-and-touch policy                                (built)
│   ├── losses/                  distill.py (Theia) and policy.py (BC, 3D summary)        (built)
│   ├── probes/linear.py         ridge probes and summary agreement                       (built)
│   ├── wrappers/                upstream collection and BC with outputs redirected       (built)
│   ├── stages/                  one entry point per stage (table below); _main.py composes the config
│   ├── report/                  metrics.json -> tables and figures (later)
│   └── cfg/
│       ├── config.yaml          defaults for every stage (collect/extract/distill, wandb)
│       ├── task/ cameras/ splits/ driver/ teachers/ encoder/
│       └── exp/                 one file per step; still R1.yaml, D2p.yaml, V5.yaml (rename)
└── tests/                       CPU tests (no Isaac Gym, no GPU); see "Running the tests"
```

`dml/sim/` wraps the upstream task (`isaacgymenvs.make(...)`) rather than copying it.
`dml/policies/depth_ref.py` loads the depth policy with rl_games and reads its 3D summary (the PointNet
feature) from the network's `pc_encoder`, so it needs no upstream patch. It applies the BC trainer's
padded-point replacement, so the depth policy sees inputs like those it was trained on (see [[architecture/modules/Upstream Task and Distillation]]).

## Pipeline stages

Each `dml` stage runs as `python -m dml.stages.<stage> exp=<name> [overrides]` (`python-feat -m …` for
`extract`). `dml/stages/_main.py` composes `dml/cfg` with Hydra's compose API, so Hydra creates no
output directories, then writes `config.yaml`, `inputs.json` and `metrics.json` to the run's artifacts.

| Stage | Needs Isaac Gym | Reads | Writes |
| --- | --- | --- | --- |
| expert RL | yes | — | run checkpoint, promoted to `pretrained/expert-v<N>` |
| upstream `collect` | yes | expert | `datasets/expert-demos-v<N>` |
| upstream BC (depth policy) | yes (creates the environment but never steps it) | demonstrations | run checkpoint, promoted to `pretrained/depth-policy-v<N>` |
| `collect` | yes | driving policy (expert for images, depth policy for paired data), camera rig, object split | `datasets/pretrain-images-v<N>`, `datasets/paired-data-v<N>` |
| `split` | no | dataset | `splits.json` inside the dataset, from `cfg/splits/`, written **before** any teacher feature |
| `extract` | no (GPU; run with `python-feat`) | image dataset, `pretrained/hf` | `datasets/<base>.<teacher>-<variant>` feature caches, each with `stats.npz` |
| `train_encoder` | no | image dataset + feature caches | run checkpoint, promoted to `pretrained/enc-<recipe>-v<N>` (`enc-dino`, `enc-dino-da`, `enc-dino-da-vits`) |
| `probe` | no | encoder + held-out objects | `artifacts/metrics.json` |
| `train_policy` | no | paired dataset, encoder (none for `enc-none`), target (`act` or `act-3d`), frozen or not | run checkpoint, promoted for reuse |
| `evaluate` | yes | any policy, camera rig (and shift), eval split | `artifacts/metrics.json`, `artifacts/eval/episodes.jsonl` |

The expert, `expert-demos` and the depth policy use upstream `isaacgymenvs/train.py` and
`isaacgymenvs/train_distillation.py`. Each gets a wrapper script with its outputs redirected (see
Traps).

## Run outputs (infra layout)

`train --name <name> -- python -m dml.stages.<stage> …` gives `RUN_ID = <UTC timestamp>-<name>`, along with
the environment variables `MLINFRA_RUN_ID`, `MLINFRA_CKPT_DIR` and `MLINFRA_OUT_DIR`. `dml/paths.py` reads
them. Without them (a local debug run) it falls back to `./runs/local-<timestamp>-<name>/`.

```
/workspace/checkpoints/<RUN_ID>/            -> gs://…/experiments/<RUN_ID>/checkpoints/
    last.pth, best.pth, step_<k>.pth        saved atomically (write *.tmp, then rename)
    tb/                                     TensorBoard
/workspace/outputs/<RUN_ID>/
    logs/train.log                          written by infra
    metadata/                               owned by infra; stages never write here
    wandb/                                  W&B's local files (WANDB_DIR); not uploaded
    artifacts/                              -> gs://…/experiments/<RUN_ID>/artifacts/
        config.yaml                         fully resolved Hydra config
        inputs.json                         dataset/pretrained names + manifest hashes + upstream RUN_IDs used
        metrics.json                        final numbers; the only file the report reads
        wandb.json                          W&B mode, entity, project, run id, URL (when W&B is on)
        eval/episodes.jsonl                 per-episode evaluation records
        figures/, videos/                   small files only
```

`metrics.json` always carries `exp`, `variant`, `seed`, `stage` and `split`, so `dml.report` can group
runs without a separate registry. The note for each experiment lists which run IDs count as results.

**Training curves** go through `dml.tracking.Tracker`, to TensorBoard always and to W&B whenever an API
key is installed (`wandb.mode=auto`; infra installs the key, see `infra/GUIDE.md`). The W&B run id and
name are the `RUN_ID`, its group is `exp_id`, its job type is the stage, and its config is the resolved
config plus the image, GPU and commit from infra's `metadata/run.json`. A resumed run continues its W&B
run. W&B failing to start never stops a run. `metrics.json` stays the record of results; W&B is for
watching.

**Run names** follow `<stage>_<thing>_s<seed>[_<variant>]`, with `_w<k>` in place of the seed for
recording workers ([[project/Paper Plan]], Appendix A). Examples: `train_expert-v2_s0`,
`collect_expert-demos_w0`, `train_depth-policy_s0`, `extract_pretrain-images_dinov2`,
`train_enc-dino-da_s0`, `probe_enc-dino-da_s0`, `train_rgb_dino-da_act-3d_s1`,
`eval_rgb_dino-da_act-3d_s1_shift-2cm`. Runs before 2026-11-19 use the old letter labels (`R1-full`,
`V5-enc-vitt-s0`).

## Datasets and frozen models

Names in GCS and on the instance cache are flat, because infra `data pull NAME` always moves a whole name.

- **Recordings** are sharded by complete trajectory, and every step carries env, trajectory and object IDs.
  - **`expert-demos-v<N>`:** the expert's demonstrations for the depth policy, in upstream's format
    (`teacher_batch_<worker>_<i>.pt` = observation vector, actions, sigmas, 808-point cloud). `data push`
    copies `.pt` files; only code sync excludes them.
  - **`pretrain-images-v<N>`:** pretraining images. RGB (uint8, 224 × 224), half at the policy
    camera's pose and half over randomized viewpoints,
    with camera position, look-at point and FOV, object ID and pose, fingertip positions, joint
    positions and tactile activations (`dml/data/schema.py` `IMAGES`). Positions are in the env frame.
  - **`paired-data-v<N>`:** policy data with the depth policy driving:
    - RGB from the policy camera, with camera parameters;
    - the 808 × 6 point cloud;
    - the 340-d observation vector, which contains the tactile activations;
    - the depth policy's action mean and sigma, and its 256-d 3D summary (stored, since the touch
      points are random each step);
    - object ID and pose.
  - Nothing is ever appended to a pushed dataset.
- **Feature caches:** `<recording>.<teacher>-<variant>`, for example `pretrain-images-v1.dinov2-l14`
  or `pretrain-images-v1.depth-anything-v2-l`. The pilot's are `axis-x-img-pilot.dinov2-l14` and
  `.clip-l14`.
- **Every dataset directory** has `MANIFEST.json` (producing run ID, config, git commit, counts, schema
  version) and, for recordings, `splits.json`.
- **Writes:** producing stages write straight into `/workspace/datasets/<name>/`, then the dataset is
  pushed explicitly with `data push <name>`. A pushed name is never modified; a change means a new `v<N>`.
- **Frozen models** used by later stages are copied from a run's checkpoint into
  `/workspace/pretrained/<name>/` with `PROVENANCE.json` (source run ID, checkpoint path, commit,
  headline metrics), then pushed with `data push <name> --pretrained`. Downstream configs refer to that
  name, never to a run directory.
- **External weights** (DINOv2, Depth Anything) are cached under `/workspace/pretrained/hf`
  (`HF_HOME` / `TORCH_HOME`), so new instances pull them from GCS instead of the internet.

**Shard format** (`dml/data/shards.py`):
- each shard is a directory with one `.npy` per field, memory-mapped on read;
- `MANIFEST.json`, written last, lists fields, shapes and shards;
- feature caches keep the recording's sample order and add `stats.npz`, the per-channel mean and std of
  the train-split tokens;
- no new dependencies.

## Experiment definitions vs. knowledge

- `dml/cfg/exp/<name>.yaml` is the executable definition of a step. It composes the `task`,
  `cameras`, `splits`, `data`, `teacher`, `encoder`, `policy` and `eval` config groups. The RGB policy
  conditions are overrides of one step (`encoder=…`, `target=…`, `freeze=…`), not separate files.
- `knowledge/experiments/` holds the step-by-step plan, designs, canonical run IDs, results and their
  interpretation. [[experiments/Experiment Plan]] maps steps to configs and names.

## Traps (infra and upstream)

- **Root-level names excluded from sync:** `runs/ outputs/ wandb/ videos/ checkpoints/ datasets/
  pretrained/ demonstration-*/`. No source directory may use them at the repo root, which is why data
  code is `dml/data/`. Nested names are allowed but avoided.
- **`*.pt *.pth *.ckpt *.tmp` never sync.** Test fixtures use small `.npz`/`.json`; weights never enter git.
- **Upstream writes inside the project tree** by default: rl_games `runs/`,
  `distill.teacher_data_dir=demonstration-*`, `distill.student_logdir=runs/student/...`, and `videos/`.
  `ckpt` never uploads these. Every wrapper must redirect them to `{CKPT_DIR}` or
  `/workspace/datasets/<name>`.
- **`metadata/` belongs to infra.** Stages write only to `CKPT_DIR` and `OUT_DIR/artifacts/`.
- **The Isaac Gym environment is Python 3.8** and pinned (NumPy 1.20.3, PyTorch 2.3.1). The ViT
  student must run in it (principle 7). The vision models run only in `python-feat` (Python 3.11).
- **Upstream `fetch_imagined_pointcloud` loops over environments in Python.** Every step that needs the
  depth policy's point cloud (`expert-demos`, `paired-data`, the depth policy's evaluation) builds
  robot and tactile points on the CPU, so measure throughput before sizing datasets.
- **Upstream picks each environment's object at random** when the environment is created, and has no
  option to choose. The object split and per-object evaluation need the object-selection patch.
- **Upstream's `successes` counter never fires for axis rotation**, so `consecutive_successes` is always
  0. Success needs our own definition in `dml.sim.evaluate`.
- **`object_class_indices_tensor` is always zero.** Upstream re-creates it as zeros right after the envs
  are built. The per-env object index is `task.object_class_indices`.
- **Cameras with `legacy_obs=True` need `++task.enableCameraSensors=True`.** That top-level task key keeps
  the graphics device; upstream's own `task.task.enableCameraSensors` does not.
- **Upstream's config composes only with Hydra 1.1 rules** (`version_base="1.1"` in `dml.sim.env`).
- **Task position tensors are already env-local**, like camera poses. Don't subtract env origins.
- **Isaac Gym draws the hand and arm links in random colors**, different in every env (visible in the
  pilot images' preview). Nothing sets it on purpose. The policy camera work replaces it with fixed
  colors ([[decisions/0010 RGB camera at the depth camera's pose]]).
- **Upstream `train.py` names its W&B project itself** (`wandb_project`, default `isaacgymenvs`), which
  overrides infra's `WANDB_PROJECT`. Upstream runs that should log need
  `wandb_activate=True wandb_project=$WANDB_PROJECT wandb_name={RUN_ID}`.

## Running the tests

Locally, in throwaway uv environments that match the two image environments:

```bash
uv run --no-project --python 3.8 --with 'torch==2.3.1' --with 'numpy<1.25' --with 'hydra-core==1.3.2' \
  --with pytest --with tensorboard --with pillow --with 'wandb==0.24.2' -- python -m pytest -q tests/
uv run --no-project --python 3.11 --with 'torch==2.5.1' --with 'numpy<2' --with 'transformers==4.46.3' \
  --with 'hydra-core==1.3.2' --with pytest --with tensorboard --with pillow -- python -m pytest -q tests/
```

The first skips the teacher tests, which need transformers. The second skips the one test that runs
real W&B offline, because wandb is only in the Isaac Gym environment. On 2026-10-29: 57 passed and 4
skipped, then 62 passed and 1 skipped.

## Verification criteria

- A test imports every `dml` subpackage except `dml.sim` with `isaacgym` blocked, and none of them fails.
- `dml.paths` resolves correctly with and without the `MLINFRA_*` variables.
- Round trip through the shard writer and reader, and splits assign each trajectory and object to
  exactly one split.
- Smoke: `train --name collect_paired-data_smoke -- python -m dml.stages.collect …` on an instance produces a
  dataset whose manifest and shapes match `schema.py`, with run artifacts uploaded by `ckpt`.
- `git status` stays clean after a full local debug run, because no outputs land in tracked paths.
