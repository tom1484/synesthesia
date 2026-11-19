# 0009 Plan follows the paper plan

Date: 2026-11-19. Status: accepted (the user's scope and corrections; the user approved the plan).
Supersedes [[decisions/0004 Plan follows the revised proposal]] and
[[decisions/0005 Start pretraining with DINOv2 and CLIP]].

## Decision

- **[[project/Paper Plan]] is the plan of record.** It is written as the final paper with results left
  blank. [[experiments/Experiment Plan]] says how each step runs and where it stands.
- **The course proposal is removed from the knowledge base.** It stays in git history:
  `git show 0ca2f36:knowledge/project/Proposal.md`.
- **Two headline experiments:**
  1. Can an RGB-and-touch policy match the depth-and-touch policy?
  2. What does each kind of distillation contribute? This is a grid of 3 encoders × 2 training targets,
     3 seeds each.
     - Encoders: no pretraining; distilled from DINOv2; distilled from DINOv2 + Depth Anything.
     - Targets: the depth policy's actions; or its actions plus its 256-number 3D summary.
- **Copying the 3D summary is a core condition, not an optional add-on.**
- **Secondary experiments:** frozen against fine-tuned encoders (with a frozen random encoder as
  control), camera shifts at evaluation, and a larger encoder (ViT-Small).
- **Dropped:**
  - the image-reconstruction encoder;
  - SAM;
  - DINOv2 + CLIP (it remains only as the pipeline pilot);
  - a second camera;
  - the policy without touch;
  - correction rounds, in which the RGB policy drives and the depth policy labels (DAgger).
- **Budget:** 10 days and under $50 of rented GPUs, from 2026-11-19.
- **Names in plain words** replace the letters R, D, V and P (Paper Plan, Appendix A). Run IDs and
  dataset names created before this keep their old labels.

## Old labels and new names

| Old | New name | Note |
| --- | --- | --- |
| R0 | `expert-smoke` | 50-epoch smoke expert, `pretrained/privteacher-axis-x-smoke` |
| R1 | `expert-v1` | run `20261101-171330-R1-full`; fails after about two turns |
| — | `expert-v2` | the retrained expert used from now on |
| D0 | `expert-demos` | the depth policy's training data |
| D1 | camera cost measurement | no dataset of its own |
| D2p | `pretrain-images-pilot` | GCS name `axis-x-img-pilot` |
| D2 | `pretrain-images` | |
| D3 | `paired-data` | |
| V0 | `enc-none` | also `enc-random-frozen`, its frozen counterpart |
| V1 (reconstruction), V3 (SAM) | dropped | |
| V2 | `enc-dino` | |
| V4 | `enc-dino-da` | now without SAM |
| V5 | `enc-pilot-dino-clip` | pipeline pilot only |
| P0 | `depth-policy` | |
| P1, P2 | `rgb_<encoder>_act`, `rgb_<encoder>_act-3d` | |
| P3a (no touch), P3b (two cameras) | dropped | |
| P4 | `enc-dino-da-vits` and its policies | Experiment 5 |

## Rationale

- **The user's research question is how distillation helps.** Copying the depth policy's 3D summary
  is half of that question, so it has to be measured in every encoder condition.
- **Two vision-model combinations are the minimum the user asked for**, and Depth Anything is the one
  closest to 3D. The no-pretraining encoder is kept as the control that says whether pretraining helps
  at all.
- **10 days and $50 fit 18 grid policies plus a few secondary ones.** Reconstruction, SAM and the
  extra ablations would double that.
- **Letters had no meaning for readers.** Names that say what each thing is make notes, configs and
  runs readable without a lookup table.

## Rejected alternatives

- **Keeping the proposal next to the paper plan.** Two plans in the tree invite citing the wrong one.
- **Keeping the letters and adding a glossary.** Every reader would still need the glossary.
