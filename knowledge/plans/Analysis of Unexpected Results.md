# Analysis of Unexpected Results

Status: **approved 2026-12-03** (user: "we should provide detailed analysis for each experiment result that
doesn't match our expectations"; then "go all G1 to G4"). G1–G3 run on `lx` beside
[[plans/Label-Swap Experiments]]; G4 on its own 1× 4090 (`g4`). See "Runs" below for what was queued.

## Four questions about information

"Does the depth policy's point cloud (or a pretrained encoder) give the policy anything?" has four
separate answers. The project has measured only the first two, and the first only for object geometry.

| Level | Question | Tool | Status |
| --- | --- | --- | --- |
| L1 present | What does a representation contain about the object? | linear probes (`dml.stages.probe`) | done: object position, spin, object − fingertips |
| L2 unique | What does it add beyond joints, touch and previous targets? | the same probes with the observation as baseline; extend to the **action** | done for geometry (summary 77% predictable from the observation; position 0.750 → 0.827); **not done for actions** |
| L3 used | Does the trained policy act on that extra part? | interventions: replace the input by its observation-predicted value, by another frame's, or by its mean; measure the action change open-loop and turns closed-loop | only out-of-distribution versions so far (black image; object hidden), which mix "loses information" with "sees an input it never saw" |
| L4 needed | Can a policy learn the task without it? | train the same student without vision | **missing**: there is no policy trained without vision |

## Each result against expectation

### R1. Pretraining does nothing on depth labels (Exp 2, Exp 3)

Expected: pretrained encoders help, most when frozen.
- **H1a: the target needs little vision.** The depth policy's action is mostly a function of the hand's own
  state. Tests: L2 for actions (R² of the depth policy's action from the observation alone, and with the
  summary or an RGB student's fused vector); L4, a blind student on the same labels (G1). If the blind
  student is within 0.3 turns of the RGB students, no encoder can matter.
- **H1b: vision is needed but easy to learn** from 640 k frames of one fixed, coloured scene. Already seen:
  a random ViT read alone gives object position R² 0.27 against 0.73 pretrained, yet inside a trained
  policy all fused vectors reach 0.85. Test: data-efficiency (G3). Pretraining should help at 5–20% of the
  data if H1b holds.
- Tier 1 and 2 of the label-swap plan test the target directly (same states, both labels).

### R2. The 3D summary (`act-3d`) adds nothing (Exp 2)

Expected: copying the summary transfers 3D understanding.
- Known (L1, L2): 77% of the summary is predictable from the observation; given the observation it adds
  little object geometry; `act-3d` fits the remaining 23% only on training shapes (readout 0.95 training,
  0.72 held-out).
- **Open: does the depth policy use that 23%?** Test (G2, L3): run the depth policy with its summary
  replaced by (a) an MLP's prediction of it from the observation, (b) the summary of a random other frame,
  (c) the training mean; compare open-loop action change and closed-loop turns with the clean policy.
  - (a) keeps about 7.7 turns: the point cloud gives this policy nothing beyond proprioception, so there was
    nothing for `act-3d` to transfer.
  - (a) collapses: the policy depends on the object-specific part, and `act-3d` fails because that part is
    learned per shape and does not transfer, not because it is empty.
- Already seen: hiding the object collapses the depth policy (0.76 turns) while the point-cloud control
  keeps 3.25. (a)–(c) separate missing information from an unfamiliar input.

### R3. Why the upstream paper finds the point cloud helps a lot

- Read upstream's ablation: which baselines (trained without vision, or inputs removed at test time),
  which tasks and objects, which metric. No notes on it exist in the knowledge tree yet.
- Our equivalent of a "no vision" baseline is the blind student (G1, L4). If it matches the depth policy
  here, our task (x-axis rotation of these 16 shapes, with touch) is largely solvable from touch and
  proprioception, and upstream's gains come from settings we did not run.
- Optional (G4): upstream's own recipe without the point cloud, for an exact comparison at the depth
  policy's budget.

### R4. RGB beats the depth policy on held-out shapes; point clouds copy the expert worst (Exp 1, E10)

Expected: a wider RGB gap on held-out shapes.
- The point-cloud control with our recipe equals the depth policy (5.87 against 5.95) and stays below RGB
  (6.5), so the gap is the modality, not upstream's training.
- Tests (offline): held-out BC of each modality on the same frames (v2 held-out stores both inputs);
  distance of held-out from training shapes in each feature space (nearest-neighbour distance ratio of
  PointNet summaries against ViT fused vectors); per-shape turns and endings; the blind student's held-out
  score (G1).

### R5. Held-out BC rises while training BC falls on expert labels (C)

- Tier 1 logs held-out BC every epoch for both labels on the same frames. If depth labels track
  validation while expert labels rise, the gap is the target (privileged information the image does not
  give on new shapes). No extra cost.

### R6. `act-3d` costs robustness (B)

- Lower priority. Known: its fused vector moves 1.3–2.7× more under corruption. Possible follow-up:
  attribute that movement to the image tokens or the observation.

## Costs (2× 4090 at $1.07/hr; added to the label-swap run)

| Item | What | GPU | Cost |
| --- | --- | --- | --- |
| Offline | action decomposition (L2), conditional probes, feature distances, per-shape tables, held-out BC curves, upstream paper | spare CPU and GPU time | $0 |
| G1 | blind student (`policy.input=none`): 2 labels × 3 seeds, 12 evals | about 3 h | about $3 |
| G2 | depth-policy interventions: an observation-to-summary MLP, a small depth-driven recording to fit it, 3 interventions × 2 evaluations | about 2 h | about $2 |
| G3 (optional) | data efficiency: none / `enc-dino-da` × 5%, 20% × 2 labels × 2 seeds, 32 evals | about 5 h | about $5 |
| G4 (optional) | upstream's recipe without the point cloud, 5,000 iterations | about 11 h | about $6–12 |

## Runs (2026-12-04)

Code: commit `77be19b` (tests 143 passed, 5 skipped, on `lx`).

- **G1, blind student** (`policy.input=none`, `dml/policies/blind.py`): the RGB student's fusion and action
  layers with the image feature fixed at zero; `driver=blind` evaluates it under `task=axis_x_pc` like the RGB
  students. Runs `train_blind_act-{x2e,x2d}_s{0,1,2}` (queue `g1`, GPU 0), evals `h_`/`eval_blind_act-*`.
- **G2, depth-policy summary interventions** (`evaluate.summary=clean|predicted|shuffled|mean`,
  `dml/policies/summary_predictor.py`): the PointNet output the actor sees is replaced (a forward hook);
  `shuffled` reassigns the same step's summaries across envs. Predictor `fit_summary_v1` (`dml.stages.fit_summary`,
  MLP 340 → 1024 → 1024 → 256 on the observation and summary fields of `paired-data-v1`, downloaded alone,
  1.5 GB): **R² 0.814 val, 0.842 held-out shapes** (ridge 0.759 / 0.800). Evals `h_`/`eval_depth_summary-*`.
- **G3, data efficiency** (`policy.train_fraction`, whole (env, episode) trajectories, fixed subset seed 0;
  `policy.val_every`): none / `enc-dino-da` × {x2e, x2d} × {5%: 100 epochs, 20%: 25 epochs (both 5 full-data
  epochs of steps, a quarter of a full run)} × seeds 0, 1. Runs `train_rgb_*_act-*_{f05,f20}_s*`
  (queues `s1e`–`s1h`, GPU 1, after the label-swap trainings); held-out evals only.
- **G4, upstream's no-point-cloud student**: upstream's own `no-pc` ablation in `distill_bc_warmup.py` (the same
  512-256-256 MLP on the student observation; `ABLATION=no-pc dml/wrappers/train_depth_policy.sh`), on
  `expert-demos-v1`, 5,000 iterations as `depth-policy-v1`; `DepthPolicy` detects a checkpoint without
  `pc_encoder` and runs it on the observation alone. Evaluated at iterations 1,000, 3,000 and 5,000 (all
  shapes) and 5,000 (held-out only). `load_demos(..., pointcloud=False)` skips rebuilding the clouds this mode
  never reads: 2.7 s per iteration (load 1.2 s, train 1.4 s) instead of 8.7 s, about 4 h for 5,000
  iterations on `g4` (run `20261204-003743-train_depth-policy-nopc_s0`; an earlier start without the fix
  was stopped after a few iterations and not uploaded).

## Results

500 episodes each, evaluation seed 0, mean actions, `task=axis_x_pc`; `eval_` = all 16 shapes, `h_` = held-out
shapes only. Standard error about 22 for both.

**G2, depth-policy summary interventions (complete, 2026-12-04 02:04 UTC):**

| Summary the actor sees | All shapes | Held-out shapes |
| --- | --- | --- |
| clean (its own) | 829.9 | 665.9 |
| predicted from the observation (R² 0.81) | 563.5 (68%) | 552.4 (83%) |
| shuffled (another env's, same step) | 82.2 (10%) | 92.8 (14%) |
| mean | 104.8 (13%) | 94.7 (14%) |

- Clean reproduces `depth-policy-v1` (852.8) within about 1 SE, so the hook changes nothing by itself.
- **L3, used: yes.** Replacing the summary with an uninformative one collapses the depth policy to 10–14%
  of its CRR: it acts on the point cloud, not just on joints and touch. (Those two conditions are also
  out of distribution, so they bound "used" from above, not "needed".)
- **What the point cloud adds beyond the observation:** a summary predicted from the observation alone keeps
  68% of CRR on all shapes and 83% on held-out shapes. The remaining gap (266 / 114) is an upper bound on
  the value of the summary's part that the observation cannot predict, because the predictor's own errors
  (R² 0.81) also cost turns.

**G1, blind student (complete, 2026-12-04 03:55 UTC):** 20 epochs, 3 seeds per label (val BC x2e 0.349,
x2d 0.105; held-out-shape BC x2e 1.22–1.25, x2d 0.20–0.22). CRR, seeds 0 / 1 / 2, mean ± standard error
over seeds:

| Labels | All shapes | Mean | Held-out shapes | Mean |
| --- | --- | --- | --- | --- |
| expert (x2e) | 453.4 / 445.5 / 479.1 | 459.3 ± 10.1 | 394.0 / 469.6 / 461.6 | 441.7 ± 24.0 |
| depth policy (x2d) | 448.0 / 445.6 / 460.2 | 451.3 ± 4.5 | 413.3 / 401.4 / 394.8 | 403.2 ± 5.4 |

- **L4, needed: yes, for about 45%.** RGB students on depth labels reach 800–820 on all shapes (3-seed
  means, #1–#6) and about 700–740 on held-out shapes; the same student without vision reaches about 455 and
  420, a little over half. Touch and proprioception alone solve part of the task, not most of it.
- The label source does not matter without vision (all shapes 459 vs 451, within noise; held-out 442 vs
  403, about 1.6 SE, suggestive at most), even though depth labels are three times easier to fit (val BC
  0.105 vs 0.349).
- The blind student is below the depth policy fed an observation-predicted summary (564 / 552). Both act on
  the observation alone, so the gap is not information: it comes from training (that actor learned on real
  summaries, on far more samples than the 12 M a student gets).
- G4's first checkpoint (upstream's own no-point-cloud student, iteration 1,000: 463.7 on all shapes) matches
  the blind student, so far.

**G4, upstream's no-point-cloud student (complete, 2026-12-04 04:44 UTC; `g4` destroyed 04:58 UTC after
checking all six runs in GCS):** run `20261204-003743-train_depth-policy-nopc_s0`, same recipe and budget as
`depth-policy-v1` without the point cloud.

| Iteration | All shapes | Held-out shapes |
| --- | --- | --- |
| 1,000 | 463.7 | |
| 3,000 | 493.9 | |
| 5,000 | 480.0 | 430.0 |
| `depth-policy-v1` (with the point cloud), 5,000 | 852.8 | 665.9 (G2 clean) |

- **R3 answered: the point cloud helps here as much as upstream says.** Under upstream's own recipe, removing
  it costs 44% of CRR on all shapes (853 → 480) and 35% on held-out shapes (666 → 430). Training had
  plateaued (3,000 → 5,000 within noise), so this is not an undertrained baseline.
- It matches our blind student (459 / 451 on all shapes, 442 / 403 held-out): two independent recipes put
  the no-vision ceiling at about 450–490 on this task.
- So vision (point cloud or RGB) is worth about 45% of the task here. What earlier looked like "the point
  cloud adds nothing" (the point-cloud control #10 at 733, below the RGB students) is a student failing to
  copy from point clouds, not point clouds lacking information.

**G3, data efficiency (complete, 2026-12-04 22:02 UTC):** held-out turns, seeds 0 / 1, and held-out BC at the
last epoch. 5% and 20% runs train for a quarter of a full run's steps (11.7k against 47.5k); 100% is the
label-swap run (seeds 0, 1 only, for a like comparison).

| Encoder, labels | 5% | 20% | 100% | Held-out BC 5% / 20% / 100% |
| --- | --- | --- | --- | --- |
| `none`, x2e | 6.83 (6.95 / 6.70) | 6.93 (6.86 / 6.99) | 6.15 (5.99 / 6.31) | 1.63 / 1.71 / 2.54 |
| `none`, x2d | 6.56 (6.53 / 6.60) | 6.54 (6.64 / 6.45) | 6.42 (6.24 / 6.61) | 0.53 / 0.40 / 0.31 |
| `enc-dino-da`, x2e | 7.04 (7.13 / 6.95) | **7.80** (7.90 / 7.70) | 6.78 (6.99 / 6.58) | 1.34 / 1.35 / 2.04 |
| `enc-dino-da`, x2d | 6.81 (6.88 / 6.73) | 7.14 (7.19 / 7.09) | 6.85 (6.93 / 6.77) | 0.53 / 0.37 / 0.26 |

- **Less training beats more on held-out shapes, most of all on expert labels.** `enc-dino-da` on x2e with
  20% of the data and a quarter of the steps reaches 7.80 held-out turns, about 1 turn above the full run
  (6.78) and above every full-data cell of the label swap (best 6.98). Episode noise gives each 2-seed mean
  an SE of about 0.13, so the gap is about 5 SE.
- It is the amount of fitting, not the amount of data: the full runs' held-out BC on x2e is lowest after
  1–3 epochs (1.2–1.4, the same as the 20% runs reach) and rises from there; see the label-swap plan's
  Results. Students are evaluated past their best for new shapes because `best.pth` is chosen on training
  shapes.
- On depth labels less data gives higher held-out BC (0.37–0.53 against 0.26–0.31) yet equal or slightly more
  turns (`enc-dino-da` 7.14 against 6.85, about 1.5 SE): BC on held-out shapes predicts turns only roughly.
- A cheap follow-up (not run): full-data training stopped at 2–5 epochs, or checkpoints saved every epoch and
  chosen on the held-out recording, to see whether every cell gains about a turn on held-out shapes.
