# 0019 GPU tools come from ml-infra

Date: 2026-12-06. Status: accepted by the user (asked for a reusable infra repo on 2026-12-05 and for this
migration on 2026-12-06). Config: `mlinfra.yaml`, `.syncignore`, `infra/check.sh`; usage: `infra/GUIDE.md`.

## Decision

The `gpu` CLI, code sync and the instance tools (`train`, `queue`, `ckpt`, `data`, `gpu-check`, `ws-init`)
come from ml-infra, a separate repo (`~/Git/ml-infra`) installed as `gpu` with
`uv tool install --editable`. This repo keeps only what is specific to it:

- `mlinfra.yaml`: the settings that were in `infra/config.yaml`, plus the two image environments, the
  `isaacgym` recipe and asset, and the project's accounts. The accounts are the Vast team `synesthesia`
  (`vast.api_key_file`), GCP project `dml-final-512920` with its bucket, and the W&B team. `project`
  stays `in-hand-rotation`, so every GCS path is unchanged.
- `infra/docker/`: the image's build context, now on its own (it used to be `infra/` so the image could
  carry the tools). The published image is unchanged; `gpu init` replaces the tools baked into it.
- `infra/smoke/`, `infra/check.sh` (PyTorch3D CUDA op, `python-feat`), `infra/GUIDE.md`, `infra/docs/VALIDATION.md`.

`infra/bin`, `infra/cli`, `infra/remote`, `infra/tests` and `infra/config.example.yaml` are deleted.
Everything `dml/` relies on ([[architecture/modules/Infra Contract]]) is unchanged: paths, `MLINFRA_*`
variables, run IDs, GCS layout, upload rules.

## Why

- One copy of the tools serves every project; fixes made in ml-infra (sync's equal-size-and-mtime skip,
  exact run snapshots) reach this project, which its own copy would not get.
- Each project brings its own accounts (user's decision, 2026-12-05). Here they are explicit in
  `mlinfra.yaml` instead of implied by whichever key `vastai` and `gcloud` hold.

## Rejected

- **Keep the in-repo copy.** Two copies drift apart; this one already lacked ml-infra's fixes.
- **Vendor ml-infra as a submodule or package dependency.** Nothing on an instance imports it (the CLI
  pushes the tools at `gpu init`), so a local editable install is enough.

## Checks

On 2026-12-06, without renting: `gpu doctor` passed; ml-infra's end-to-end checks (40) passed on this
project's published image; the Dockerfile in its new context built with every environment layer from
cache. Not yet run on a rented GPU.
