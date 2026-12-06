---
workflow-version: 1
---

# Project

## Objective

Find out whether an RGB-based policy can acquire enough of a depth-and-tactile Robot
Synesthesia PointNet policy's spatial understanding for in-hand rotation that the depth
camera can be removed at deployment. The deployed policy receives RGB images, tactile
activations (as ordinary inputs, not projected into the image or into 3D points), robot
state and task information. Depth is used only in training, through the PointNet reference.

Two kinds of distillation are compared:

- **From vision models:** one compact RGB encoder (ViT-Tiny) is pretrained to copy the
  features of DINOv2, or of DINOv2 + Depth Anything, against an encoder without
  pretraining.
- **From the depth policy:** after a simulator-only expert and the depth-and-touch PointNet
  policy are trained, RGB-and-touch policies learn by imitation. They copy either the depth
  policy's actions, or its actions plus its 256-number 3D summary.

Secondary experiments cover frozen against fine-tuned encoders, camera shifts at evaluation,
and a larger encoder.

The plan of record is `knowledge/project/Paper Plan.md`, written as the final paper. How each
step runs, and the names used everywhere, are in `knowledge/experiments/Experiment Plan.md`.

The baseline is the released Robot Synesthesia codebase, vendored here. All experiments
run in Isaac Gym simulation on rented Vast.ai GPUs. The primary task is axis rotation
over object set `C`.

## Repository Map

Upstream research code. Patch it only in small, clearly marked changes:

- `isaacgymenvs/`: Isaac Gym task, environment base and Hydra configs.
  - `tasks/allegro_arm_morb_axis.py`: the Allegro-on-xArm rotation task (all tasks).
  - `tasks/base/vec_task.py`: camera sensors, depth point clouds, robot and tactile points.
  - `cfg/`: Hydra configs, `config.yaml` for RL and `config_distill.yaml` for distillation.
  - `train.py`: entry for RL teacher training.
  - `train_distillation.py`: entry for demonstration collection and BC students.
- `distillation/`: upstream teacher→student pipeline.
  - `rl_pytorch/rl_pytorch/distill/distill_collect.py`: collection.
  - `distill_bc_warmup.py`: behavior cloning.
- `rl_games/`: vendored rl_games, with PPO and network builders. One infra patch: atomic `safe_save`.
- `scripts/`: upstream launch scripts (`teacher_*`, `collect_*`, `bc_*`).
- `assets/urdf/`: robot and object models (object sets `ball`, `cross`, `C`).
- `object_pc_embeddings_C_pretrain_mug.pkl`: per-object shape embeddings used by the axis task's privileged observation.

Project code:

- `dml/`: our research package. Layout and conventions are in
  `knowledge/plans/Experiment Code Layout.md`.
  - Built so far: data formats, the simulator image recorder, teacher feature extraction,
    Theia-style encoder distillation, and training curves (TensorBoard, plus W&B when a key
    is installed).
  - Built since: evaluation with Robot Synesthesia's protocol (`dml.stages.evaluate`).
  - Policies, probes and the report are stubs.
  - Run stages as `python -m dml.stages.<stage> exp=<name>`; `extract` runs with `python-feat`.
- `tests/`: CPU tests for `dml/`, runnable without Isaac Gym or a GPU. The commands that run
  them under Python 3.8 and 3.11 are in the plan's "Running the tests".
- `mlinfra.yaml`, `infra/`: Vast.ai GPU workflow. The `gpu` CLI, code sync and the on-instance
  `train` / `ckpt` / `data` tools are ml-infra, a separate repo (`tom1484/ml-infra`) shared
  across projects and pinned here as the git submodule `infra/ml-infra` (`gpu` runs that copy);
  `mlinfra.yaml` holds this project's settings. `infra/` keeps the project's
  part: the pinned Docker image (`infra/docker/`), smoke scripts, the `gpu-check` hook, and
  `infra/GUIDE.md` (this project's usage). Test results from when the tools lived here are in
  `infra/docs/VALIDATION.md`.

Project docs and knowledge:

- `readme.md`, `install.md`: upstream usage and installation (kept as published).
- `.ai/PROJECT.md`: this file.
- `knowledge/`: project knowledge (git-tracked).

Never in the repository: run outputs, datasets and weights. On GPU instances they live
under `/workspace/{checkpoints,outputs,datasets,pretrained}`, and in GCS under
`gs://<bucket>/in-hand-rotation/{experiments,datasets,pretrained}`. The root names
`runs/`, `outputs/`, `wandb/`, `videos/`, `checkpoints/`, `datasets/`, `pretrained/`,
`demonstration-*/` and the files `*.pt`, `*.pth`, `*.ckpt` are excluded from code sync and
git, so source code must not use them.

## Knowledge System

Project knowledge is available at `knowledge/`.

- Start with `knowledge/project/Current State.md`.
- Use `knowledge/Home.md` to navigate detailed notes.
- Paper notes live in `knowledge/papers/`; original source material lives in `knowledge/references/papers/`.
- The step-by-step experiment plan, experiment designs and run results live in `knowledge/experiments/`.

## Context Loading

For substantial work:

1. Read this file.
2. Read `knowledge/project/Current State.md`.
3. Determine which project area is relevant to the current task.
4. Follow only relevant links or folders; do not recursively load the knowledge tree.
5. Inspect source code and tests whenever implementation behavior matters.

For work that runs on GPU instances, also read `infra/GUIDE.md` (and ml-infra's docs it points to). For anything that writes
outputs or datasets, also read `knowledge/plans/Experiment Code Layout.md`.

## Sources of Truth

When information conflicts:

1. Source code is authoritative for current implementation behavior.
2. Tests are authoritative for verified expected behavior.
3. Active plans describe intended changes, not necessarily current behavior.
4. Architecture notes summarize the implementation and may become stale.
5. Research notes contain external findings and hypotheses, not implementation facts.
6. `Current State.md` is a status and navigation document, not technical authority.

Two further rules apply here:

- Run results come only from `artifacts/metrics.json` of runs stored in GCS
  (`experiments/<RUN_ID>/`). Notes cite run IDs; they do not replace them.
- `knowledge/project/Paper Plan.md` is the user-approved plan, written as the final paper
  with results left blank. Agents change its design only with the user's approval, and fill
  in results as runs finish. Decision records made after its approval date override it.
  The earlier course proposal is in git history only
  (`knowledge/decisions/0009 Plan follows the paper plan.md`).

## Agent Roles

- Research work maintains paper notes, syntheses, ideas, and experiment proposals.
- Engineering work inspects the implementation, maintains plans, changes code and tests, and updates affected architecture notes.
- Experiment work launches runs through the infra tools, records run IDs and outcomes in
  `knowledge/experiments/`, and never treats local scratch output as a result.
- All agents preserve links between evidence, ideas, plans, implementation, and results.

## Documentation Responsibilities

- Make small, obvious corrections when encountered.
- Use structured workflows for substantial plans, architecture changes, research synthesis, and handoffs.
- Update `knowledge/project/Current State.md` after meaningful changes to active work or next actions.
- Record durable decisions with rationale and rejected alternatives under `knowledge/decisions/`.
- When a run becomes part of a result, add its run ID and outcome to the matching note in `knowledge/experiments/`.
- Changes to the GPU tools themselves go in the ml-infra repo (pushed there first), never in
  this one; this repo only moves the `infra/ml-infra` pin ("Updating ml-infra" in
  `infra/GUIDE.md`). When this project's settings, image or usage change, update `mlinfra.yaml`
  and `infra/GUIDE.md`, not the knowledge copies.
