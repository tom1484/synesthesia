# Depth policy

Step 5 of [[experiments/Experiment Plan]]: the depth-and-touch PointNet policy (`depth-policy`), trained by
upstream's behavior cloning (`distill_bc_warmup.py`, via `dml/wrappers/train_depth_policy.sh`) on
`expert-demos-v1` (5.12 M transitions of `expert-v2`, [[decisions/0016 Compact demonstration files]]).

## Run `20261121-065727-train_depth-policy-v1_s0` (2026-11-21)

- `w4090` (RTX 4090, Ryzen 5 5500), queue `bc-v1`, capped at 5,000 iterations (user's choice; early stop
  on plateau). Each iteration: 4 random files (204,800 transitions), one pass of 128 minibatches of
  1,600; 7.7 s (load 3.1 s, train 4.2 s).
- Checkpoints evaluated as they appear by `dml/wrappers/eval_depth_ckpts.sh` (queue `evalwatch-v1`):
  paper protocol, 500 episodes over all 16 shapes (`objectAssign` random, as for the expert), mean
  actions, seed 0. "Held-out" is the `c-pilot` split's four shapes; BC never saw them.

| Iteration | Run | CRR | TTF (s) | Turns (held-out / training shapes) | Max turns | Full 50 s | Tilt / drift / fall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | `20261121-080216-eval_depth_train_depth-policy-v1_s0_it500` | 609.0 ± 509.5 | 27.8 ± 19.7 | 5.64 (5.10 / 5.82) | 12.5 | 37% | 45% / 6% / 15% |
| 1,000 | `20261121-090646-eval_depth_train_depth-policy-v1_s0_it1000` | 656.6 ± 515.7 | 29.3 ± 20.0 | 6.06 (5.15 / 6.36) | 12.5 | 42% | 46% / 7% / 10% |
| 2,000 | `20261121-111517-eval_depth_train_depth-policy-v1_s0_it2000` | 704.3 ± 509.5 | 30.8 ± 19.7 | 6.49 (5.49 / 6.81) | 12.6 | 45% | 46% / 5% / 7% |
| 3,000 | `20261121-132348-eval_depth_train_depth-policy-v1_s0_it3000` | 775.7 ± 493.3 | 33.8 ± 18.9 | 7.15 (6.33 / 7.42) | 12.9 | 50% | 40% / 5% / 7% |
| 4,000 | `20261121-153119-eval_depth_train_depth-policy-v1_s0_it4000` | 803.8 ± 486.5 | 34.6 ± 18.7 | 7.43 (6.53 / 7.72) | 12.6 | 52% | 42% / 3% / 6% |
| 5,000 | `20261121-173949-eval_depth_train_depth-policy-v1_s0_it5000` | **852.8 ± 476.5** | **36.1 ± 18.1** | **7.83 (6.42 / 8.29)** | 12.8 | **57%** | 38% / 4% / 4% |

(`expert-v2`, the teacher, same protocol: CRR 1112.4, TTF 44.8 s, 10.17 turns (9.23 / 10.47), 85% full,
14% / 2% / 0%; [[experiments/Expert]].)

- **Iteration 500:** 55% of the expert's reward and 55% of its turns. Shapes differ widely: the regular
  blocks (obj1, obj3, obj5, obj7) reach CRR 900–1,130, the cylinders and obj4, obj14, obj16 80–380.
  The object falls in 15% of episodes, against none for the expert.
- **Iteration 1,000:** CRR +48 (one run's standard error is about 23, so about 1.5 standard errors of
  the difference); training shapes +0.54 turns, held-out shapes flat (+0.05); falls 15% → 10%.
  Per-shape numbers move by ±100–200 between checkpoints, about their sampling noise (~31 episodes each).
- **BC loss is still falling** (log, mean over 50 iterations): 0.963 (0–49), 0.577 (50), 0.459 (200),
  0.399 (400), 0.374 (600), 0.361 (800), 0.345 (1,000), 0.335 (1,200), 0.325 (1,400), 0.317 (1,600),
  0.311 (1,800), 0.304 (2,000): about 4% per 200 iterations, slowing to 2%.
- **Iteration 2,000:** CRR +48 over 1,000 (again about 1.5 standard errors), now three steps in the same
  direction: 609 → 657 → 704. Held-out shapes moved this time (+0.34 turns); falls 10% → 7%. Tilt
  still ends 46% of episodes. 63% of the expert's reward.
- **Iteration 3,000:** CRR +71, the largest step yet (about 2.2 standard errors of the difference);
  held-out shapes +0.84 turns (6.33), tilt endings 46% → 40%. 70% of the expert's reward. BC loss
  0.304 (2,000) → 0.300 → 0.296 → 0.292 → 0.289 → 0.284 (3,000): still falling, about 1.5% per 200.
- **Iteration 4,000:** CRR +28 (about 0.9 standard errors: within noise), turns +0.28, held-out +0.20.
  72% of the expert's reward. Gains per 1,000 iterations: +48 (1,000 → 2,000), +72, +28. BC loss 0.284
  (3,000) → 0.280 → 0.276 → 0.275 → 0.271 → 0.266 (4,000): still about 1.5% per 200 iterations.
- **Resuming BC is not wired up:** `distill_bc_warmup.py` has `student_load` (weights and input
  normalization) but nothing calls it, there is no `student_resume` setting in `train_distillation.py`,
  and neither the optimizer state (saved in every checkpoint) nor the iteration counter is restored.
  Extending past the cap needs that patch first.
- **Iteration 5,000 (end of the run, 17:40 UTC, exit 0):** CRR +49 (about 1.5 standard errors), training
  shapes +0.57 turns, held-out shapes flat (6.42 against 6.53 at 4,000: within noise; flat since 3,000).
  Falls 4%, tilt 38%. 77% of the expert's reward, 77% of its turns. BC loss 0.266 (4,000) → 0.263 →
  0.264 → 0.257 → 0.255 → 0.252 (4,950–4,999): still falling slowly.
- **Run summary:** reward rose at every checkpoint (609 → 657 → 704 → 776 → 804 → 853) and had not
  clearly plateaued at the cap; the held-out shapes stopped improving after 3,000, so further gains
  would mostly be on the training shapes. All 101 checkpoints (every 50 iterations) are in GCS. About
  10.7 h on `w4090`.

## Promoted (2026-11-21)

**`depth-policy-v1` = iteration 5,000** (the user's choice, on the recommendation above): copied in GCS to
`pretrained/depth-policy-v1/model.pth` (md5 identical to `model_bc_5000.pth`) with `PROVENANCE.json`.
`dml/cfg/driver/depth_policy_v1.yaml` and `dml/cfg/depth/depth_policy_v1.yaml` read it. The run's source
snapshot equals commit `6e83071` except an uncommitted `Current State.md`.
