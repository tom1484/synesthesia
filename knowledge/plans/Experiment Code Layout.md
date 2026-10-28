# Experiment Code Layout

Status: **proposed, not implemented** (2026-10-28). Rationale and rejected alternatives:
[[decisions/0001 Experiment code organization]]. Experiment list: [[experiments/Experiment Matrix]].
Infra contract this plan depends on: [[architecture/modules/Infra Contract]].

This plan defines where experiment code lives, how stages hand work to each other, and where every
output goes. It fixes conventions, not implementations; each stage gets its own implementation plan
when work on it starts.

## Principles

1. **Upstream stays where it is.** `isaacgymenvs/`, `rl_games/`, `distillation/`, `scripts/` and
   `assets/` are patched only for things that cannot live outside them: RGB capture, a configurable
   camera rig, and the axis contact-count fix. Each patch carries a `# dml:` comment and is listed in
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

## Repository layout

```
synesthesia/
├── isaacgymenvs/ rl_games/ distillation/ assets/ scripts/   upstream (minimal, marked patches)
├── infra/                       GPU workflow (unchanged by this plan)
├── dml/
│   ├── __init__.py
│   ├── paths.py                 the only place that knows /workspace/* and MLINFRA_* env vars
│   ├── data/
│   │   ├── schema.py            field names, dtypes, shapes, units of a recording step
│   │   ├── shards.py            sharded writer/reader + MANIFEST.json
│   │   ├── splits.py            object/trajectory splits -> splits.json
│   │   └── datasets.py          torch Datasets over recordings + feature caches
│   ├── sim/                     ONLY isaacgym-dependent code
│   │   ├── cameras.py           camera rigs: view A, view B, perturbed viewpoints, resolution
│   │   ├── record.py            runs a policy in the task and writes data/ shards
│   │   └── evaluate.py          fixed evaluation episodes -> metrics + episodes.jsonl
│   ├── teachers/
│   │   ├── dinov2.py            frozen DINOv2 feature extractor
│   │   ├── depth_anything.py    frozen Depth Anything extractor
│   │   └── pointcloud.py        PointNet-like depth-only teacher (trained, then frozen)
│   ├── encoders/                RGB student backbone, per-teacher heads, two-view fusion
│   ├── policies/                P0–P4 networks: point-cloud / RGB / tactile / state branches,
│   │                            fusion, action head (reuses upstream network builders where possible)
│   ├── losses/                  feature, depth, pooled/local point-cloud, fused-feature (P3) losses
│   ├── probes/                  held-out geometry probes (depth near hand/object, object pose, contact)
│   ├── stages/                  one Hydra entry point per stage (table below)
│   ├── report/                  metrics.json -> tables and figures
│   └── cfg/
│       ├── config.yaml          defaults
│       ├── task/                axis task settings (axis, object set, envs)
│       ├── cameras/             rig definitions
│       ├── splits/              held-out objects / trajectories
│       ├── data/ teacher/ encoder/ policy/ eval/
│       └── exp/                 one file per condition: V0.yaml, V1.yaml, V2.yaml, P0.yaml, P1.yaml,
│                                P2-V0.yaml … P4-2view-camshift.yaml
└── tests/                       CPU tests for dml/ (no Isaac Gym, no GPU)
```

`dml/sim/` wraps the upstream task (`isaacgymenvs.make(...)`) rather than copying it.

## Pipeline stages

Each stage runs as `python -m dml.stages.<stage> exp=<ID> [overrides]`.

| Stage | Needs Isaac Gym | Reads | Writes |
| --- | --- | --- | --- |
| privileged teacher RL | yes | — | run checkpoint, promoted to `pretrained/privteacher-axis-<ax>-v<N>` |
| `collect` | yes | privileged teacher | `datasets/axis-<ax>-rgbd-v<N>` |
| `split` | no | dataset | `splits.json` inside the dataset, written **before** any teacher feature |
| `extract` | no (GPU) | dataset, `pretrained/hf` | `datasets/<base>.<teacher>-<variant>` feature caches |
| `train_pc_teacher` | no | dataset depth points + object pose | run checkpoint, promoted to `pretrained/pcteacher-…` |
| `train_encoder` | no | dataset + feature caches | run checkpoint, promoted to `pretrained/enc-V<k>-…` |
| `probe` | no | encoder + held-out split | `artifacts/metrics.json` |
| `train_policy` | no | dataset (+ frozen encoder; + P0 for P3) | run checkpoint, promoted for reuse |
| `evaluate` | yes | policy (+ encoder), camera rig, eval split | `artifacts/metrics.json`, `artifacts/eval/episodes.jsonl` |

The privileged teacher uses upstream `isaacgymenvs/train.py`. It gets a wrapper script with its
outputs redirected (see Traps).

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
    artifacts/                              -> gs://…/experiments/<RUN_ID>/artifacts/
        config.yaml                         fully resolved Hydra config
        inputs.json                         dataset/pretrained names + manifest hashes + upstream RUN_IDs used
        metrics.json                        final numbers; the only file the report reads
        eval/episodes.jsonl                 per-episode evaluation records
        figures/, videos/                   small files only
```

`metrics.json` always carries `exp`, `variant`, `seed`, `stage` and `split`, so `dml.report` can group
runs without a separate registry. The note for each experiment lists which run IDs count as results.

**Run names** follow `<EXP>-<stage>[-<variant>]-s<seed>`. Examples: `V1-enc-s0`, `V2-probe-s0`,
`P2-V2-s1`, `P4-2view-camshift-s0`, `axis-z-collect-w0`.

## Datasets and frozen models

Names in GCS and on the instance cache are flat, because infra `data pull NAME` always moves a whole name:

- **Recordings:** `axis-<ax>-rgbd-v<N>`. Sharded by complete trajectory. Each step holds RGB (uint8),
  depth (metric, float16), segmentation, camera intrinsics and extrinsics per env and view, robot joint
  state, tactile activations (the thresholded values the policy sees, plus raw forces), object pose and
  ID, teacher action and sigma, the upstream student observation vector, and the upstream 808-point cloud
  for P0/P1.
- **Feature caches:** `<recording>.<teacher>-<variant>`, for example `axis-z-rgbd-v1.dinov2-s14` or
  `axis-z-rgbd-v1.pcteacher-v1`.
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

The file format for shards is decided in the `dml/data` implementation plan. The default is
NumPy `.npz` per shard plus a JSON index: no new dependencies, and nothing named `*.pt`.

## Experiment definitions vs. knowledge

- `dml/cfg/exp/<ID>.yaml` is the executable definition of a condition. It composes the `task`,
  `cameras`, `splits`, `data`, `encoder`, `policy` and `eval` config groups.
- `knowledge/experiments/<ID> ….md` holds the design, the canonical run IDs, the results and the
  interpretation. [[experiments/Experiment Matrix]] maps one to the other.

## Traps (infra compatibility)

- **Root-level names excluded from sync:** `runs/ outputs/ wandb/ videos/ checkpoints/ datasets/
  pretrained/ demonstration-*/`. No source directory may use them at the repo root, which is why data
  code is `dml/data/`. Nested names are allowed but avoided.
- **`*.pt *.pth *.ckpt *.tmp` never sync.** Test fixtures use small `.npz`/`.json`; weights never enter git.
- **Upstream writes inside the project tree** by default: rl_games `runs/`,
  `distill.teacher_data_dir=demonstration-*`, `distill.student_logdir=runs/student/...`, and `videos/`.
  `ckpt` never uploads these. Every wrapper must redirect them to `{CKPT_DIR}` or
  `/workspace/datasets/<name>`.
- **`metadata/` belongs to infra.** Stages write only to `CKPT_DIR` and `OUT_DIR/artifacts/`.
- **The image is Python 3.8** and pinned (NumPy 1.20.3, PyTorch 2.3.1). DINOv2 and Depth Anything need
  new packages, which means editing `infra/docker/requirements.in`, running `lock.sh`, then
  `gpu image build --push`. Python 3.8 limits which versions work.
- **Upstream `fetch_imagined_pointcloud` loops over environments in Python.** Collection with robot and
  tactile points is CPU-bound, so measure throughput before sizing datasets.

## Verification criteria

- A test imports every `dml` subpackage except `dml.sim` with `isaacgym` blocked, and none of them fails.
- `dml.paths` resolves correctly with and without the `MLINFRA_*` variables.
- Round trip through the shard writer and reader, and splits assign each trajectory and object to
  exactly one split.
- Smoke: `train --name axis-z-collect-smoke -- python -m dml.stages.collect …` on an instance produces a
  dataset whose manifest and shapes match `schema.py`, with run artifacts uploaded by `ckpt`.
- `git status` stays clean after a full local debug run, because no outputs land in tracked paths.
