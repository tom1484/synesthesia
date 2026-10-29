# Experiment Code Layout

Status: **proposed, not implemented** (2026-10-28, revised the same day for the revised proposal:
[[decisions/0004 Plan follows the revised proposal]]). Rationale and rejected alternatives:
[[decisions/0001 Experiment code organization]]. Experiment list: [[experiments/Experiment Matrix]].
Infra contract this plan depends on: [[architecture/modules/Infra Contract]].

This plan defines where experiment code lives, how stages hand work to each other, and where every
output goes. It fixes conventions, not implementations; each stage gets its own implementation plan
when work on it starts.

## Principles

1. **Upstream stays where it is.** `isaacgymenvs/`, `rl_games/`, `distillation/`, `scripts/` and
   `assets/` are patched only for things that cannot live outside them:
   - the axis contact-count fix (done);
   - RGB capture at 224 × 224 with a configurable camera rig;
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
7. **The RGB policy has to run in the simulator image.** Evaluation and DAgger run `dml.encoders` and
   `dml.policies` next to Isaac Gym, so those must work on the image's Python 3.8 and PyTorch 2.3.1. The
   foundation-model teachers run only in `extract`, which may use a separate environment.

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
│   │   ├── cameras.py           camera rigs: fixed view A, view B, randomized pretraining viewpoints,
│   │   │                        evaluation perturbations; 224 x 224 RGB
│   │   ├── record.py            runs a driving policy in the task and writes data/ shards
│   │   ├── dagger.py            RGB policy drives, P0 labels -> a new paired dataset version
│   │   └── evaluate.py          fixed evaluation episodes -> metrics + episodes.jsonl
│   ├── teachers/                frozen foundation-model feature extractors, used only by `extract`
│   │   ├── dinov2.py
│   │   ├── sam.py
│   │   └── depth_anything.py
│   ├── encoders/                ViT-Tiny/Small backbone, per-teacher translators, reconstruction
│   │                            decoder, spatial tokens -> 256-d visual vector, two-view fusion
│   ├── policies/
│   │   ├── depth_ref.py         loads the upstream P0 checkpoint: actions + its 256-d PointNet feature
│   │   └── rgb.py               encoder -> 256-d; fusion with tactile + robot state -> 256-d;
│   │                            + non-visual obs -> 512-256-256 action MLP, as upstream
│   ├── losses/                  BC action loss (as upstream), PointNet-feature loss (P2),
│   │                            teacher-feature losses, reconstruction loss
│   ├── probes/                  held-out geometry probes (object position, hand–object geometry)
│   ├── stages/                  one Hydra entry point per stage (table below)
│   ├── report/                  metrics.json -> tables and figures
│   └── cfg/
│       ├── config.yaml          defaults
│       ├── task/                axis task settings (axis, object set, envs)
│       ├── cameras/             rig definitions
│       ├── splits/              held-out objects
│       ├── data/ teacher/ encoder/ policy/ eval/
│       └── exp/                 one file per condition: V0.yaml … V4.yaml, P0.yaml, P1.yaml, P2.yaml,
│                                P3a.yaml, P3b.yaml, P4.yaml
└── tests/                       CPU tests for dml/ (no Isaac Gym, no GPU)
```

`dml/sim/` wraps the upstream task (`isaacgymenvs.make(...)`) rather than copying it.
`dml/policies/depth_ref.py` loads P0 with rl_games and reads the PointNet feature from the network's
`pc_encoder`, so it needs no upstream patch. It applies the BC trainer's padded-point replacement, so P0
sees inputs like those it was trained on (see [[architecture/modules/Upstream Task and Distillation]]).

## Pipeline stages

Each `dml` stage runs as `python -m dml.stages.<stage> exp=<ID> [overrides]`.

| Stage | Needs Isaac Gym | Reads | Writes |
| --- | --- | --- | --- |
| privileged teacher RL (R1) | yes | — | run checkpoint, promoted to `pretrained/privteacher-axis-<ax>-v<N>` |
| upstream `collect` (D0) | yes | privileged teacher | `datasets/axis-<ax>-demo-v<N>` |
| upstream BC (P0) | yes (creates the environment but never steps it) | demonstrations | run checkpoint, promoted to `pretrained/depthref-axis-<ax>-v<N>` |
| `collect` | yes | driving policy (P0; R1 for the pilot), camera rig, object split | `datasets/axis-<ax>-pilot`, `-img-v<N>`, `-paired-v<N>` |
| `split` | no | dataset | `splits.json` inside the dataset, from `cfg/splits/`, written **before** any teacher feature |
| `extract` | no (GPU; may use a separate Python environment) | image dataset, `pretrained/hf` | `datasets/<base>.<teacher>-<variant>` feature caches |
| `train_encoder` | no | image dataset + feature caches | run checkpoint, promoted to `pretrained/enc-V<k>-<arch>-v<N>` |
| `probe` | no | encoder + held-out objects | `artifacts/metrics.json` |
| `train_policy` | no | paired dataset, encoder (none for V0) | run checkpoint, promoted for reuse |
| `dagger` | yes | RGB policy, P0, camera rig | the next paired dataset version |
| `evaluate` | yes | policy (+ encoder) or P0, camera rig, eval split | `artifacts/metrics.json`, `artifacts/eval/episodes.jsonl` |

R1, D0 and P0 use upstream `isaacgymenvs/train.py` and `isaacgymenvs/train_distillation.py`. Each gets
a wrapper script with its outputs redirected (see Traps).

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

**Run names** follow `<EXP>-<stage>[-<variant>]-s<seed>`. The encoder and its architecture are part of
the variant, and collection workers use `-w<k>` in place of a seed. Examples: `R1-rl-s0`, `P0-bc-s0`,
`D3-collect-w0`, `V2-enc-vitt-s0`, `V2-probe-vitt-s0`, `P1-train-V2-s0`, `P2-eval-V2-camshift-s1`,
`P4-train-V2-vits-s0`.

## Datasets and frozen models

Names in GCS and on the instance cache are flat, because infra `data pull NAME` always moves a whole name.

- **Recordings** are sharded by complete trajectory, and every step carries env, trajectory and object IDs.
  - **`axis-<ax>-demo-v<N>`:** P0's demonstrations, in upstream's format
    (`teacher_batch_<worker>_<i>.pt` = observation vector, actions, sigmas, 808-point cloud). `data push`
    copies `.pt` files; only code sync excludes them.
  - **`axis-<ax>-img-v<N>`:** pretraining images. RGB (uint8, 224 × 224) over randomized viewpoints,
    camera intrinsics and extrinsics, object ID and pose, fingertip positions, tactile activations.
  - **`axis-<ax>-paired-v<N>`:** policy data with P0 driving:
    - RGB from view A (and view B), with camera parameters;
    - the 808 × 6 point cloud;
    - the 340-d observation vector, which contains the tactile activations;
    - P0's action mean and sigma, and its 256-d PointNet feature;
    - object ID and pose.
  - **DAgger rounds** write new paired versions. Nothing is ever appended to a pushed dataset.
- **Feature caches:** `<recording>.<teacher>-<variant>`, for example `axis-x-img-v1.dinov2-vits14` or
  `axis-x-img-v1.sam-vitb`.
- **Every dataset directory** has `MANIFEST.json` (producing run ID, config, git commit, counts, schema
  version) and, for recordings, `splits.json`.
- **Writes:** producing stages write straight into `/workspace/datasets/<name>/`, then the dataset is
  pushed explicitly with `data push <name>`. A pushed name is never modified; a change means a new `v<N>`.
- **Frozen models** used by later stages are copied from a run's checkpoint into
  `/workspace/pretrained/<name>/` with `PROVENANCE.json` (source run ID, checkpoint path, commit,
  headline metrics), then pushed with `data push <name> --pretrained`. Downstream configs refer to that
  name, never to a run directory.
- **External weights** (DINOv2, SAM, Depth Anything) are cached under `/workspace/pretrained/hf`
  (`HF_HOME` / `TORCH_HOME`), so new instances pull them from GCS instead of the internet.

The file format for `dml` shards is decided in the `dml/data` implementation plan. The default is
NumPy `.npz` per shard plus a JSON index, which needs no new dependencies.

## Experiment definitions vs. knowledge

- `dml/cfg/exp/<ID>.yaml` is the executable definition of a condition. It composes the `task`,
  `cameras`, `splits`, `data`, `teacher`, `encoder`, `policy` and `eval` config groups.
- `knowledge/experiments/<ID> ….md` holds the design, the canonical run IDs, the results and the
  interpretation. [[experiments/Experiment Matrix]] maps one to the other.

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
- **The image is Python 3.8** and pinned (NumPy 1.20.3, PyTorch 2.3.1). The ViT student must run in it
  (principle 7). DINOv2, SAM and Depth Anything need new packages, so either change the image (edit
  `infra/docker/requirements.in`, run `lock.sh`, then `gpu image build --push`) or run `extract`
  elsewhere. Python 3.8 limits which versions work.
- **Upstream `fetch_imagined_pointcloud` loops over environments in Python.** Every step that needs P0's
  point cloud (D0, D3, DAgger, P0 evaluation) builds robot and tactile points on the CPU, so measure
  throughput before sizing datasets.
- **Upstream picks each environment's object at random** when the environment is created, and has no
  option to choose. The object split and per-object evaluation need the object-selection patch.
- **Upstream's `successes` counter never fires for axis rotation**, so `consecutive_successes` is always
  0. Success needs our own definition in `dml.sim.evaluate`.

## Verification criteria

- A test imports every `dml` subpackage except `dml.sim` with `isaacgym` blocked, and none of them fails.
- `dml.paths` resolves correctly with and without the `MLINFRA_*` variables.
- Round trip through the shard writer and reader, and splits assign each trajectory and object to
  exactly one split.
- Smoke: `train --name D1-collect-smoke -- python -m dml.stages.collect …` on an instance produces a
  dataset whose manifest and shapes match `schema.py`, with run artifacts uploaded by `ckpt`.
- `git status` stays clean after a full local debug run, because no outputs land in tracked paths.
