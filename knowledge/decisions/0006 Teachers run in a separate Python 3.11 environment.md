# 0006 Teachers run in a separate Python 3.11 environment

Date: 2026-10-28. Status: accepted (the user's suggestion). Resolves the "Vision dependencies on
Python 3.8" question in [[project/Open Questions]].

## Decision

- **Teachers in their own environment.** Frozen teachers (DINOv2, CLIP; later SAM, Depth Anything) run
  only in the `extract` stage, inside a second environment in the instance image:
  - location: `/opt/conda/envs/feat`, called as `python-feat`;
  - contents: Python 3.11, PyTorch 2.5.1 with CUDA 12.1, transformers 4.46.3, hydra-core 1.3.2;
  - lockfiles: `infra/docker/feat-environment.yml`, `feat-requirements.in` and `locks-feat/`, re-locked
    with `infra/docker/lock.sh feat`.
- **The student ViT is our own code** (`dml/encoders/vit.py`). Everything that runs next to Isaac Gym
  (recording, encoder and policy training, DAgger, evaluation) stays in the Python 3.8 environment with
  no new packages.
- **Stages talk only through datasets.** Feature caches are datasets (`<recording>.<teacher>`), so the
  two environments never import each other's code paths. The `dml` package imports cleanly in both;
  the tests run under 3.8 and 3.11.

## Rationale

- **Isaac Gym pins Python 3.8, and the teachers are needed offline only.** Their features are computed
  once and cached, as Theia does, so they never have to share a process with the simulator.
- **The Isaac Gym environment stays as validated.** Adding transformers to it would mean old versions
  (the last ones supporting 3.8) and a re-lock of a working environment.
- **Later teachers need a recent transformers anyway.** Newer SAM and Depth Anything ports require
  Python ≥ 3.9.

## Rejected alternatives

- **transformers 4.46 or timm ports inside the Python 3.8 environment.** Probably workable for DINOv2
  and CLIP, but it changes the validated environment and dead-ends at newer teachers.
- **A separate image for extraction.** It doubles image builds and needs a second instance type or a
  container switch; one image with two environments keeps `train` usage the same.
- **timm for the student.** It is a new dependency in the simulator environment for about 60 lines of
  standard ViT.

## Status of the image

- **Pushed** (2026-10-29) as `ghcr.io/tom1484/synesthesia-env:py38-cu121-8a9790f078a1` and pinned in
  `infra/docker/IMAGE`. The tag differs from the first local build (`62a04f3fc37b`) because the W&B
  tools changed `infra/remote/`, which is part of the image. The push had to run from the user's
  terminal: the agent's session can't read the Docker login from the macOS keychain.
- **`dev`** was launched from the previous image. The same environment was installed there from
  `locks-feat/` at the same path.
