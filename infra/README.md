# infra: this project's part of the GPU workflow

The GPU workflow (the `gpu` CLI, instance tools, code sync, `train`/`ckpt`/`data`) is ml-infra,
a separate repo (`~/Git/ml-infra`) shared across projects. This project's settings are in
`mlinfra.yaml` at the repo root. How this project uses it: [`GUIDE.md`](GUIDE.md).

What is here:

| Path | What |
| --- | --- |
| `GUIDE.md` | this project's settings and accounts, the image, running the baseline, project-specific problems |
| `docker/` | the image's build context: `Dockerfile`, the two environments' inputs and lockfiles (`locks/`, `locks-feat/`), and `IMAGE`, the digest instances launch |
| `check.sh` | project section of `gpu-check` (`remote.check`) |
| `smoke/` | scaled-down upstream training scripts, timing and evaluation helpers |
| `docs/VALIDATION.md` | what was tested on rented GPUs while the tools lived in this repo (until 2026-12-06) |

The tools used to be here too (`infra/bin/gpu`, `infra/cli/`, `infra/remote/`, `infra/tests/`,
`infra/config.yaml`). They were moved into ml-infra and removed from this repo on 2026-12-06; git
history has them.
