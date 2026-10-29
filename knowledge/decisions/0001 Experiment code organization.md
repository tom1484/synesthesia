# 0001 Experiment code organization

Date: 2026-10-28. Status: accepted (layout proposed; implementation pending).
Plan: [[plans/Experiment Code Layout]]. The rationale's wording was updated the same day for the revised
proposal ([[decisions/0004 Plan follows the revised proposal]]); the decision itself is unchanged.

## Decision

- All new research code goes in one top-level package, `dml/`, with Hydra configs in `dml/cfg/` and
  CPU tests in `tests/`.
- Upstream directories are patched minimally, with marked patches.
- Only `dml/sim/` may import Isaac Gym.
- Stages exchange only named, immutable datasets and frozen models (`datasets/<name>`,
  `pretrained/<name>`).
- Run outputs follow the infra per-run layout, with results in `artifacts/metrics.json`.

## Rationale

- **Comparisons depend on running the same code paths.** The pretraining recipes (V0–V4) and the RGB
  policy conditions (P1–P4) each change one factor, while data readers, the fusion module, the action
  head and the evaluation episodes stay the same. One package with config-level variants makes this
  structural rather than a matter of discipline.
- **Most stages need no simulator.** Feature extraction, encoder distillation, probes and BC run on
  cached data. Keeping Isaac Gym out of them allows CPU tests on a Mac and avoids Isaac Gym's import-order
  and Python 3.8 constraints where they don't apply. Recording, DAgger and evaluation are the simulator
  stages, all in `dml/sim/`.
- **The infra already defines storage.** It owns run IDs, `CKPT_DIR`/`OUT_DIR`, GCS mapping and
  dataset caching, so reusing its layout means no second system of record.
- **Immutable named artifacts make lineage checkable.** Each run's `inputs.json` names exactly what it
  consumed. This matters because the object split must be fixed before any demonstrations or teacher
  features are produced.

## Rejected alternatives

- **Extend `distillation/` or `isaacgymenvs/` in place.** This mixes our code with vendored code, makes
  upstream diffs unreadable, and pulls Isaac Gym into every module.
- **One package per track** (`vision/`, `policy/`). The tracks share data, splits and evaluation code;
  splitting them would duplicate those or create cross-package imports.
- **A results registry file** (CSV or database) in the repo. It duplicates what `metrics.json` in GCS
  already records. Knowledge notes list canonical run IDs instead.
- **Datasets as experiment artifacts** under `experiments/<RUN>/`. Downstream stages would have to
  address data by run ID, and `data pull` caching would not apply.
- **Our own launcher or tmux layer.** The infra `train` tool already provides it.
