# 0004 Plan follows the revised proposal

Date: 2026-10-28. Status: accepted. Proposal: [[project/Proposal]] (revised). The first version stays in
git history: `git show 52d4cf7:knowledge/project/Proposal.md`.

## Decision

- The revised proposal replaces the first one in [[project/Proposal]].
- Experiment IDs follow the rows of the revised proposal's tables. §3.1 gives V0–V4 and §3.2 gives
  P0–P4, with P3 split into P3a and P3b. [[experiments/Experiment Matrix]] defines them. The first
  proposal used the same letters for different experiments; the table below maps them.
- The plan drops what only the first version needed and adds what the revision introduces (listed
  below). [[plans/Experiment Code Layout]], [[project/Open Questions]], [[project/Current State]] and
  the decisions that cited the first version are reconciled with it.

## What the revision changed

- **No point-cloud teacher in visual pretraining.** Pretraining uses only foundation-model teachers,
  because the task-specific PointNet doesn't exist yet at that stage (§1). PointNet knowledge is
  transferred at the policy stage instead, by matching the depth policy's intermediate feature (P2).
- **Pretraining recipes:** from scratch, reconstruction (VAE-style), DINOv2, DINOv2 + SAM, and
  DINOv2 + SAM + Depth Anything (§3.1). SAM is new. A frozen DINOv2 policy encoder and a measured-depth
  target are no longer conditions.
- **A fixed student encoder:** ViT-Tiny/16 at 224 × 224 (DeiT-Tiny size, about 5–6 M parameters), with
  spatial patch tokens and one training-only translator per teacher. A ViT-Small check (about 22 M)
  follows if the first RGB policy underperforms (§4.1, §4.2).
- **A fixed policy interface** (§4.2):
  - The encoder's spatial features are compressed to a 256-d visual vector.
  - A fusion module combines that vector with tactile activations and robot observations into a 256-d
    fused vector.
  - The fused vector is concatenated with the depth reference's non-visual observations and fed to the
    reference's 512 → 256 → 256 action MLP.
- **Action labels come from the depth policy (P0)**, not the privileged teacher. DAgger with P0 as the
  expert is optional; if it is used, it applies to every compared RGB model (§4.2).
- **Tactile input:** the depth policy with tactile input moved to a separate branch is gone. The tactile
  question is now RGB with and without tactile activations (§3.2).
- **Outcomes:**
  - Measured: manipulation success, achieved rotation, drops, and the gap to P0 on held-out objects.
  - Failures are broken down by object shape, occlusion and camera position.
  - Inference time is no longer an outcome.
  - Camera robustness is tested with controlled camera-position perturbations at evaluation.

## Old and new experiment IDs

| First proposal | Meaning there | Revised plan |
| --- | --- | --- |
| V0 | frozen DINOv2 as the policy encoder | dropped; DINOv2 is a distillation teacher (V2) |
| V1 | DINOv2 + Depth Anything + measured depth | closest is V4 (adds SAM, no measured depth) |
| V2 | V1 plus a depth-only point-cloud teacher | dropped; P2 transfers PointNet knowledge instead |
| P0 | spatially fused depth reference | P0, same role |
| P1 | depth with tactile in a separate branch | dropped |
| P2 | RGB + tactile with the V0–V2 encoders | P1 (action imitation), for each of V0–V4 |
| P3 | the best P2 plus matching P0's fused feature | P2 (action + PointNet feature), for each of V0–V4 |
| P4 | two views; changed camera viewpoints | P3b (two views); camera perturbations at evaluation |
| — | — | new: V0 scratch, V1 reconstruction, V3 DINOv2 + SAM, P3a without tactile, P4 ViT-Small |

R0 and R1 keep their meaning. The data IDs are redefined as D0–D3.

## Rationale

- **IDs that follow the proposal's tables** let the matrix be read side by side with the proposal.
  Reusing the letters is safe: no run, dataset, frozen model or config was ever created under an old ID,
  so the old meanings survive only in git history before this change.
- **Dropped work is removed, not deferred.** Keeping it as "deferred" would suggest commitments the
  proposal no longer makes. This note and git history keep the record.

## Rejected alternatives

- **New letters for the revised IDs.** They avoid reusing V and P, but lose the pretraining/policy
  split the letters signal, and the mapping table above already resolves old references.
- **Keeping the first proposal next to the revised one.** Two proposals in the tree invite citing the
  wrong one.
