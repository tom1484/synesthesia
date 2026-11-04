# Experiment Matrix

Gives every experiment in [[project/Proposal]] an ID and maps it to its planned config, inputs and
status. The proposal holds the designs; this note doesn't repeat them. When an experiment starts, create
`experiments/<ID> <short name>.md` with the design details, canonical run IDs and results, and link it
here. Code conventions: [[plans/Experiment Code Layout]].

IDs follow the rows of the proposal's tables: §3.1 gives V0–V4 and §3.2 gives P0–P4. They were assigned
on 2026-10-28, when the proposal was revised. Notes and commits from before then use the same letters
for different experiments; [[decisions/0004 Plan follows the revised proposal]] maps old to new. V5 and
D2p are additions outside the proposal ([[decisions/0005 Start pretraining with DINOv2 and CLIP]]).

All conditions use the axis task over object set `C` ([[decisions/0002 Axis rotation as the primary task]]),
one object split with held-out object identities, and the same evaluation episodes. Axis: x
([[decisions/0007 Rotate about the x axis]]). Split: `c-pilot`, one held-out shape per family
([[decisions/0008 Hold out one shape per family]]).

## Prerequisites and data

| ID | What | Produces | Depends on | Status |
| --- | --- | --- | --- | --- |
| R0 | Fix the axis contact layout; axis teacher smoke on infra | working `teacher_axis` | [[decisions/0003 Pad axis contact slots to 49]] | **done** 2026-10-28: run `20261028-154826-axis-smoke` (x-axis, 512 envs, 50 epochs, exit 0, best reward 0.34 → 16.53) |
| R1 | Privileged teacher RL, x axis, all 16 shapes | `pretrained/privteacher-axis-x-v1` | R0 | reset patch done 2026-11-01 (simulation unchanged, checked): 22,533 env-steps/s at 8192 envs on an RTX 3090 with a fast CPU (8.4 GB, GPU 92% busy), so upstream's 2.63 B steps take about 32.5 h. **Full run done** 2026-11-03 (`20261101-171330-R1-full`, 33.1 h): reward −26 → 204, best 214.6; mean episode length 117 of 500 steps. **Evaluated** 2026-11-03 with the paper's protocol: CRR 208, TTF 12.7 s, against the paper's 986 and 45.1 s; episodes end near whole turns of orientation. **Diagnosed** 2026-11-04: ends cluster where the observed quaternion returns to its start value, and the policy is sensitive to its sign, so a retrain is needed to go further. See [[experiments/R1 Privileged teacher]] |
| D0 | P0's demonstrations: R1 rollouts on the training objects with `multi-modality-plus` point clouds (upstream `collect`) | `datasets/axis-x-demo-v1` | R1, object-selection patch | not started |
| D1 | Recorder pilot: 224 × 224 RGB from the fixed view, synchronized with the point cloud, tactile, robot state and actions; measures throughput and bytes per step | `datasets/axis-x-pilot` | `dml.sim` recorder, camera patch; R1 drives until P0 exists | not started |
| D2p | Pilot of D2: the R0 smoke teacher drives 256 envs; one camera per env at a random viewpoint (224 × 224) every 8 steps; split `c-pilot` | `datasets/axis-x-img-pilot` (25,600 images: train 18,167, val 933, test 6,500) | R0 | **done** 2026-10-29: run `20261029-025350-D2p-collect-w0` |
| D2 | Pretraining images: RGB across training objects, hand configurations, contacts and camera viewpoints, plus held-out objects for probes only | `datasets/axis-x-img-v1` and its teacher feature caches | D1 checks | not started |
| D3 | Paired policy data, with P0 driving: RGB (view A, plus view B for P3b), point cloud, tactile, robot observations, P0's actions and PointNet features | `datasets/axis-x-paired-v1` | P0, D1 checks | not started |

## Visual pretraining (proposal §3.1, §4.1)

Every recipe trains the same ViT-Tiny/16 at 224 × 224 (DeiT-Tiny size), keeps its spatial patch tokens,
and uses one training-only translator per teacher. Probes (object position, relative hand–object
geometry) run on held-out objects. The policy results, not probe or feature-matching scores, decide
whether a teacher helps.

| ID | Recipe | Inputs | Outputs | Status |
| --- | --- | --- | --- | --- |
| V0 | From scratch (no pretraining) | — | none: the policy trains a randomly initialized encoder | not started |
| V1 | Reconstruction (VAE-style encoder) | D2 | `pretrained/enc-V1-vitt-v1`, probes | not started |
| V2 | DINOv2 feature distillation | D2, DINOv2 cache | `pretrained/enc-V2-vitt-v1`, probes | not started |
| V3 | DINOv2 + SAM | D2, DINOv2 and SAM caches | `pretrained/enc-V3-vitt-v1`, probes | not started; after the first policy comparison |
| V4 | DINOv2 + SAM + Depth Anything | D2, all three caches | `pretrained/enc-V4-vitt-v1`, probes | not started; after V3 |
| V5 | DINOv2 + CLIP, Theia-style (not in the proposal; [[decisions/0005 Start pretraining with DINOv2 and CLIP]]) | D2p, caches `.dinov2-l14` and `.clip-l14` | encoder checkpoint, val/test losses | **done** on D2p 2026-10-29 (pipeline check): run `20261029-032748-V5-enc-vitt-s0`, val main 0.283, test 0.286. Repeated 2026-10-30 on W&B with identical numbers (`20261030-011801-V5-enc-vitt-s0`). Seeds 0–2: val main 0.2839 ± 0.0005, test 0.2866 ± 0.0005 (`…-040609-V5-enc-vitt-s1`, `…-054453-V5-enc-vitt-s2`); see [[experiments/V5 DINOv2 and CLIP distillation]] |

Configs: `dml/cfg/exp/V<k>.yaml`.

## Policies (proposal §3.2, §4.2)

P1 and P2 hold the observations, training data (D3), fusion module, action head and evaluation episodes
fixed, and change only the encoder or the distillation target. P3 and P4 change one more factor on the
strongest configuration.

| ID | What | Varies | Inputs | Outputs | Status |
| --- | --- | --- | --- | --- | --- |
| P0 | Depth-and-tactile PointNet reference: the upstream `multi-modality-plus` student, trained with the upstream BC trainer | — | D0 | `pretrained/depthref-axis-x-v1`, eval metrics | not started |
| P1 | RGB action imitation (BC on P0's actions) | encoder: V0–V4 | D3, encoder | eval metrics | not started |
| P2 | RGB action imitation plus matching P0's 256-d PointNet feature with the fused vector | encoder: V0–V4 | D3, encoder | eval metrics | not started |
| P3a | RGB without tactile input | strongest P1/P2 configuration | D3, encoder | eval metrics | not started |
| P3b | Two RGB views: one shared encoder, view features fused back to one 256-d vector | strongest configuration | D3 with view B, encoder | eval metrics | not started |
| P4 | ViT-Small encoder (about 22 M parameters), run only if the first RGB policy underperforms | strongest recipe | D2, D3 | `pretrained/enc-V<k>-vits-v1`, eval metrics | not started |

- **Configs:** `dml/cfg/exp/P<n>.yaml`. The encoder is a config group, for example `encoder=V2`.
- **Optional DAgger**, if simulator time allows: the RGB policy drives and P0 labels. It applies to
  every compared RGB model or to none. Runs that use it carry the variant `dagger`.

## Evaluation (all policies, P0 included)

- **Episodes:** held-out object identities, identical initial states, several training seeds.
- **Conditions:** one view, two views (P3b), and the depth reference P0.
- **Camera robustness:** controlled camera-position perturbations (`eval=camshift`).
- **Metrics:** success (definition still open, see [[project/Open Questions]]), achieved rotation,
  drops, and the gap to P0 on held-out objects.
- **Failure breakdown:** by object shape, occlusion and camera position.

## Order of work

From the proposal's training sequence (§4.2) and scope decision (§4.1). D2p and V5 started first, at the
user's request, because they need no policy beyond the R0 smoke teacher.

1. R1, D0 and P0, with D1 alongside.
2. D2 and D3; the V0, V1 and V2 encoders; P1 and P2 with each of them, using one fixed camera.
3. Once that comparison works: V3, then V4, each with P1 and P2.
4. P3a, P3b and camera perturbations; P4 if the first RGB policy underperforms; DAgger if time allows.
