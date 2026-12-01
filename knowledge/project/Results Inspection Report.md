# Results Inspection Report

Date: 2026-11-25; updated 2026-12-01 with the seven follow-ups run on 2026-11-30, folded into every
section (rows marked † are new). Plan: [[plans/Results Inspection]] (approved 2026-11-24). Questions:
[[project/Paper Plan]]. Earlier results: [[project/Current State]] and
[[plans/Noise and Expert-Label Experiments]].

Every number below comes from a run in GCS (`gs://dml-final-512920-mlinfra/in-hand-rotation/experiments/`).
`python -m dml.report.inspection <dir>` rebuilds the evaluation tables from downloaded `metrics.json` and
`episodes.jsonl` files.

## Verdicts at a glance

| Question | Verdict | One line |
| --- | --- | --- |
| Exp 1: can RGB match depth? | **Answered: yes, and better on held-out shapes (3 seeds)** | On held-out shapes (500 episodes each), all 11 depth-label RGB students get 6.36–6.74 turns against the depth policy's 5.95 ± 0.20 (107–113%); 3-seed means #1 6.53, #5 6.36, #6 6.54. On training shapes RGB gets 91–97% of the depth policy. The expected pattern (a wider gap on held-out shapes) is reversed. The depth side's calibration noise does not explain it (6.10 with exact calibration). |
| Exp 2: what does each distillation add? | **Answered on clean frames (null); mechanism answered** | Neither pretraining nor `act-3d` changes turns on clean frames (3 seeds, every effect within ±0.4 turns). `act-3d` aligns the fused vector with the 3D summary but adds no object information: 77% of the summary is predictable from joints and touch alone. Under noise, pretraining helps and `act-3d` hurts (B; 1 training seed). |
| Exp 2 interaction | **Answered (nothing to interact) on depth labels** | Both main effects are null. On expert labels, pretraining does help (C). |
| Exp 3: frozen or fine-tuned? | **Answered (null), 1 seed** | Frozen ≈ fine-tuned for every encoder, and a frozen *random* ViT-Tiny does as well as frozen `enc-dino` or `enc-dino-da` (all 12 cells 7.16–7.56 turns on all shapes, 6.36–6.74 held-out). On clean frames with depth labels, control does not need pretrained features. |
| Exp 4: camera shifts | **Answered: RGB's extra fragility was the training-noise confound** | Everything collapses by 4 cm or 10°. Trained at one exact camera pose, RGB is more fragile than depth at 1 cm and 2°. #5 retrained with the depth policy's 1 cm per-env jitter matches it at 2°, 5° and 10° and beats it at 1 and 2 cm (7.00 vs 6.45; 5.76 vs 3.93), at no clean cost (1 seed). |
| Exp 5: larger encoder | **Answered (null), 1 seed** | ViT-S gives no gain under either target (`act`: 7.58 all, 6.41 held-out, against ViT-Tiny's 7.48 / 6.36). The question assumed an RGB gap on held-out shapes, which does not exist. |
| A: depth policy at the students' budget | **Answered as a measurement; interpretation confounded** | 3.8–3.9 turns at the students' 12 M samples, against 7.18 for E1 (3 seeds) copying the same expert with our recipe; it compares two recipes (S4). |
| C: expert labels | **Answered (3 seeds)** | Pretraining helps on expert labels: E5 − E1 = +1.08 ± 0.13 turns on all shapes and +0.55 ± 0.09 on held-out shapes, positive in every seed, against −0.08 and −0.17 on depth labels. The RGB students' held-out BC anomaly is a real generalization gap in copying a privileged teacher. The point-cloud control copies the expert worst, with or without the ±5 clamp (4.62 / 4.83 held-out). |
| B: perception noise | **Answered** | The conditions change both sensors' inputs as specified (N1). Equal pixel damage is not equal input damage: dropout and blobs thin a point set but corrupt an image. Masks held for a whole episode change the depth policy by at most 4% and cost RGB more, so fresh per-frame masks did not favour the depth policy (S5 refuted). |
| Vision removed (new) | **Answered** | All policies need vision (blind: 0.1–2.7 turns). Hiding only the object collapses the depth policy (0.76 turns). The point-cloud control on the same input keeps 3.25, so this dependence comes from upstream's training, not from the modality. |
| Overfitting check | **Answered** | No BC overfitting. CRR at epoch 10 exceeds epoch 20 by 1.9 SE (suggestive only). |

## All policies at a glance

Every trained policy on clean frames, in turns per episode. "All shapes", "training shapes" and "held-out
(all-shape eval)" come from the 500-episode evaluation over all 16 shapes (its held-out part is about 123
episodes); "held-out-only" is the 500-episode evaluation on the 4 held-out shapes, the main metric. 3-seed
rows are seed means (seed SE 0.02–0.19; held-out-only seeds in brackets). For 1-seed rows the episode SE
is about 0.20 / 0.23 / 0.40 / 0.20 across the four columns. † = run in the 2026-11-30 follow-ups.

| Policy | Labels | Seeds | All shapes | Training shapes | Held-out (all-shape eval) | Held-out-only | % of depth (held-out-only) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| expert `expert-v2` (simulator state) | – | 1 | – | – | – | 8.77 | 147% |
| depth policy (depth + touch, upstream) | – | 1 (2 evals) | 7.69 | 8.08 | 6.49 | 5.95 | 100% |
| #1 none, `act` | depth | 3 | 7.56 | 7.86 | 6.62 | 6.53 (6.44 / 6.66† / 6.50†) | 110% |
| #2 none, `act-3d` | depth | 3 | 7.37 | 7.68 | 6.44 | – | – |
| #3 `enc-dino`, `act` | depth | 3 | 7.37 | 7.60 | 6.65 | 6.42 (seed 0) | 108% |
| #4 `enc-dino`, `act-3d` | depth | 3 | 7.34 | 7.69 | 6.26 | – | – |
| #5 `enc-dino-da`, `act` | depth | 3 | 7.48 | 7.75 | 6.65 | 6.36 (6.28 / 6.45† / 6.36†) | 107% |
| #6 `enc-dino-da`, `act-3d` | depth | 3 | 7.47 | 7.69 | 6.81 | 6.54 (6.51 / 6.69† / 6.44†) | 110% |
| #7 `enc-dino-da` frozen, `act` | depth | 1 | 7.36 | 7.49 | 6.96 | 6.44 | 108% |
| #8 `enc-dino-da` frozen, `act-3d` | depth | 1 | 7.32 | 7.61 | 6.43 | – | – |
| `enc-dino` frozen, `act` † | depth | 1 | 7.41 | 7.68 | 6.59 | 6.59 | 111% |
| `enc-dino` frozen, `act-3d` † | depth | 1 | 7.38 | 7.66 | 6.53 | 6.56 | 110% |
| random ViT-Tiny frozen, `act` † | depth | 1 | 7.45 | 7.67 | 6.77 | 6.74 | 113% |
| random ViT-Tiny frozen, `act-3d` † | depth | 1 | 7.16 | 7.37 | 6.49 | 6.55 | 110% |
| ViT-S `enc-dino-da-vits`, `act` † | depth | 1 | 7.58 | 7.82 | 6.86 | 6.41 | 108% |
| #9 ViT-S `enc-dino-da-vits`, `act-3d` | depth | 1 | 7.32 | 7.51 | 6.75 | – | – |
| #5-jitter: #5 trained with 1 cm per-env camera jitter † | depth | 1 | 7.29 | 7.51 | 6.59 | 6.65 | 112% |
| #10 point-cloud control, `act` | depth | 1 | 6.74 | 7.14 | 5.54 | 5.87 | 99% |
| #10 with the ±5 input clamp † | depth | 1 | 6.81 | 7.01 | 6.20 | 5.77 | 97% |
| E1 none, `act` | expert | 3 (2†) | 7.18 | 7.45 | 6.35 | 6.07 (5.99 / 6.02† / 6.19†) | 102% |
| E5 `enc-dino-da`, `act` | expert | 3 (2†) | 8.26 | 8.63 | 7.13 | 6.62 (6.63 / 6.74† / 6.50†) | 111% |
| E10 point-cloud control | expert | 1 | 5.69 | 5.93 | 4.97 | 4.62 | 78% |
| E10 with the ±5 input clamp † | expert | 1 | 5.68 | 5.88 | 5.07 | 4.83 | 81% |

## Standard of evidence

- **Main metric:** turns per episode on the 4 held-out shapes ([[decisions/0011 Success and the main metric]]).
  - The new held-out-only evaluations (`h_*`: 500 episodes on the held-out shapes) give SE ≈ 0.20 turns.
  - The earlier all-shape evaluations give SE ≈ 0.20 overall and ≈ 0.40 on their ~123 held-out episodes.
- **Seeds:** Experiment 2's grid (#1–#6) and E1/E5 have 3 training seeds. On the all-shape evaluations'
  held-out episodes their spread is SD 0.14–0.33 (3-seed SE 0.08–0.19); on held-out-only evaluations
  (#1, #5, #6, E1, E5) it is SD 0.09–0.13, about one episode SE. Everything else is 1 seed, where
  training-seed spread (SD up to ~0.3 turns) is not in the SE. A single-seed gap counts only beyond about
  0.6 turns, or ~65 CRR.
- **Episodes:** each evaluation is 500 episodes, one per env, from fixed starts (evaluation seed 0).

## Settings checks

The Phase 1 audit read each run's command, `config.yaml`, logs and source snapshot.

- **Evaluation protocol:** identical across every compared run (500 episodes, evaluation seed 0, mean
  actions, `task=axis_x_pc`).
- **Trainings:** each used its intended encoder, target, weight (0.3), epochs (20) and data.
- **Pretrained encoders:** loaded with strict keys. The frozen runs train 1.75 M parameters.
- **Noise reruns:** the `noisefix` runs contain the depth fix `c1d16fa`.
- **Seeds:** the seed-dependent code differences between runs are benign.

| Suspicion | Verdict | Evidence |
| --- | --- | --- |
| S1: clean conditions differ between the sensors | **Confirmed in code; no effect on clean scores** | `vec_task.py`: each env's pose used to turn depth into points is off by N(0, 1 cm) in x and y (measured: 1.23 cm mean, 3.18 cm max), fixed at env creation. The depth policy was trained with it; the RGB camera sits at the exact pose. With the true pose (`evaluate.exact_calibration`): held-out 6.10 ± 0.20 against 5.95 ± 0.20; all shapes 7.74 against 7.75 (CRR 842 against 841). It explains Exp 4's RGB fragility: #5 trained with the same jitter is as robust as the depth policy (follow-up 3). |
| S2: the point-cloud control lacks the ±5 input clamp | **Confirmed; mattered only for BC on expert-driven held-out data; fixed by `policy.obs_clamp`** | `PointCloudPolicy.normalize` had no clamp. On depth-driven data the largest input is \|z\| = 21 and held-out BC is 0.090 (val 0.095). On expert-driven held-out data, inputs reach 1e5 and BC averages 280 (median 0.72); resetting the one dead touch input brings it to 1.36. Retrained with `obs_clamp=5`: held-out BC 1.18, turns unchanged (C). |
| S3: padding on clean frames | **Moot** | Clean frames always have ≥ 716 in-box points (median 807; 22,464 frames), so repeat padding never runs on them. Upstream also replaces padding points before PointNet (`fill_padding`). |
| S4: step A compares recipes | **Stands** (no new runs) | See A. |
| S5: masks differ between the sensors | **Same distribution; fresh draws every frame, which does not favour depth** (follow-up 6) | Shared-geometry IoU between the two sensors' masks: blobs 0.77–0.83, occlusion 0.93–0.97 (view resolution). Persistent masks (one per episode) change the depth policy by at most 4% and cost RGB more (B). |
| Do blobs and dropout really change the point cloud? (your example) | **Yes, as specified, and the cloud barely changes** | Object pixels lost match the nominal level: dropout 9.8/29.8/50.5/80.0/94.9% (nominal 10/30/50/80/95), blobs 9.7/30.0/50.4%. After farthest-point sampling, object coverage within 1 cm stays 0.80–0.99 until 80% dropout. See N1. |
| Agreement metric (new) | **Flawed as planned; replaced** | Cosine between the fused vector and the summary needs shared coordinates. Only `act-3d` asks for them, so `act` scores about 0 whatever it holds (0.00 ± 0.02 measured). A linear readout of the summary replaces it. |
| Rotation probe target (new) | **Flawed as planned; replaced** | The full orientation (rot6) scores R² ≈ 0.05 for every representation, the student observation included. The shapes look the same every 90° or 180° about the spin axis. cos/sin of 2θ and 4θ (`spin_2x`, `spin_4x`) are the visible part. |
| Training data never exercises one touch sensor (new) | **Found; matters only for the unclamped control** | Touch sensor 16 (observation entry 60 in each of the 4 stacked frames) is constant on the training shapes in both paired datasets (std at the normalizer's floor). It fires in 0.5% of expert-driven held-out samples (1% on obj12 and obj14). Resetting it leaves the RGB students' held-out BC unchanged (2.654 → 2.654; 1.911 → 1.912). Other constant entries are constant by design: the zeroed arm joints and targets, and the spin axis. |
| Held-out paired sets are smaller recordings (new) | **Checked: no bias** | They recorded 80 rounds per env (`collect.frames=80`), against 2,500 for the training sets. I suspected early-episode states only, but their samples span steps 0–500 like the training sets. BC by step is flat (expert labels: 1.9–2.8 at every step bin for E1). |

## Experiment 1: can an RGB policy match the depth policy?

**Purpose.** Is the RGB-and-touch policy a substitute for the depth-and-touch policy? The Paper Plan
expected a large share of the depth policy's turns on training shapes and a wider gap on held-out shapes.

**Evidence** (turns; held-out-only evaluations, 500 episodes each, SE ≈ 0.20 per evaluation; 3-seed
rows give the seed mean ± SE and the seeds; success, survival and endings are averaged over seeds):

| Policy | Held-out | % of depth | Success | Survival (s) | Tilt / drift / fall |
| --- | --- | --- | --- | --- | --- |
| expert (`expert-v2`, simulator state) | 8.77 | 147% | 70% | 39.4 | 0.28 / 0.11 / 0.00 |
| depth policy | 5.95 | 100% | 36% | 27.7 | 0.60 / 0.09 / 0.03 |
| #1 none, `act` | 6.53 ± 0.06 (6.44 / 6.66 / 6.50) | 110% | 42% | 30.4 | 0.54 / 0.01 / 0.05 |
| #3 `enc-dino`, `act` | 6.42 | 108% | 41% | 29.6 | 0.55 / 0.01 / 0.05 |
| #5 `enc-dino-da`, `act` | 6.36 ± 0.05 (6.28 / 6.45 / 6.36) | 107% | 39% | 29.5 | 0.56 / 0.01 / 0.06 |
| #6 `enc-dino-da`, `act-3d` | 6.54 ± 0.07 (6.51 / 6.69 / 6.44) | 110% | 42% | 30.4 | 0.53 / 0.01 / 0.06 |
| #7 `enc-dino-da` frozen, `act` | 6.44 | 108% | 41% | 29.9 | 0.55 / 0.01 / 0.06 |
| `enc-dino` frozen, `act` † | 6.59 | 111% | 42% | 30.5 | 0.53 / 0.01 / 0.06 |
| `enc-dino` frozen, `act-3d` † | 6.56 | 110% | 42% | 30.4 | 0.54 / 0.01 / 0.05 |
| random ViT-Tiny frozen, `act` † | 6.74 | 113% | 43% | 31.3 | 0.52 / 0.01 / 0.05 |
| random ViT-Tiny frozen, `act-3d` † | 6.55 | 110% | 42% | 30.6 | 0.52 / 0.02 / 0.05 |
| ViT-S `enc-dino-da-vits`, `act` † | 6.41 | 108% | 41% | 29.6 | 0.53 / 0.01 / 0.07 |
| #5-jitter † | 6.65 | 112% | 44% | 31.1 | 0.52 / 0.00 / 0.06 |
| #10 point-cloud control, `act` | 5.87 | 99% | 36% | 28.0 | 0.57 / 0.01 / 0.07 |
| #10 with the ±5 clamp † | 5.77 | 97% | 36% | 27.4 | 0.57 / 0.03 / 0.06 |
| E1 none, `act`, expert labels | 6.07 ± 0.06 (5.99 / 6.02 / 6.19) | 102% | 38% | 28.5 | 0.58 / 0.01 / 0.05 |
| E5 `enc-dino-da`, `act`, expert labels | 6.62 ± 0.07 (6.63 / 6.74 / 6.50) | 111% | 42% | 30.2 | 0.56 / 0.00 / 0.03 |
| E10 point-cloud control, expert labels | 4.62 | 78% | 28% | 22.4 | 0.55 / 0.14 / 0.12 |
| E10 with the ±5 clamp † | 4.83 | 81% | 27% | 23.3 | 0.58 / 0.05 / 0.12 |

On training shapes (all-shape evaluations), the depth policy gets 8.08 turns. Depth-label RGB students get
7.37–7.86 (91–97%; the 3-seed cells 7.60–7.86), and E5 gets 8.63 (107%, 3 seeds).

**Verdict: answered (3 seeds).**
- On held-out shapes every depth-label RGB student beats the depth policy: 6.36–6.74 turns (107–113%),
  all 11 students, 15 evaluations counting seeds.
- With 3 seeds the margin is +0.41 (#5), +0.58 (#1) and +0.59 (#6) turns, 2–3 SE against the depth
  policy's single evaluation. The seed spread (SD 0.09–0.13) is below the episode SE.
- The two all-shape evaluations of the depth policy gave 6.49 ± 0.30 on their held-out episodes, within
  noise of 5.95, so the RGB edge is small. "RGB ≥ depth on held-out shapes" holds in both kinds of
  evaluation.

**Why the result differs from the expectation** (a wider gap on held-out shapes):
1. **The depth policy drops more on new shapes:** 8.08 → 5.95 (−26%), against 7.86 → 6.44 (−18%) for
   #1. Its held-out episodes end by tilt more often (0.60 against 0.53–0.58).
2. **Not S1.** The depth policy's points carry a ~1 cm per-env calibration error; the RGB camera is
   exact. With the true camera pose, the depth policy gets 6.10 ± 0.20 on held-out shapes, against 5.95.
   That is within noise and still below every RGB student.
3. **The students distil a smoothed version of the depth policy.** They are trained on its mean actions
   over 640 k states with a smaller BC error. N1 measures the clean-frame action gap between each
   student and the depth policy at 0.19–0.21, about 6% of the action norm (3.24).
4. **The point-cloud control (#10), trained exactly like the RGB students,** gets 5.87 (5.77 with the
   ±5 clamp), the same as the depth policy. Our recipe on point clouds does not beat the depth policy; on images it does. So the RGB
   edge is not a recipe effect alone.
5. **The depth policy leans on the object's points more than any student.** With the object removed
   from its input, it gets 0.76 turns. #10, on the same point clouds, keeps 3.25. A policy that depends on
   the exact object geometry is plausibly hurt more by new geometry. This is consistent with the larger
   drop, but not proven.

**Gap.** The depth policy is a single upstream training run with one held-out-only evaluation.

## Experiment 2: what does each kind of distillation contribute?

**Purpose.** A 3 encoders × 2 targets grid, 3 seeds each. The plan expected both sources to help. It also
expected `act-3d` to raise agreement and the 3D probe, with turns following the probe.

**Evidence: turns** (all-shape evaluations, mean ± SE over 3 seeds; held-out = their ~123 held-out
episodes):

| Encoder | `act` all | `act-3d` all | `act` held-out | `act-3d` held-out |
| --- | --- | --- | --- | --- |
| none | 7.56 ± 0.15 | 7.37 ± 0.07 | 6.62 ± 0.11 | 6.44 ± 0.19 |
| `enc-dino` | 7.37 ± 0.08 | 7.34 ± 0.17 | 6.65 ± 0.08 | 6.26 ± 0.14 |
| `enc-dino-da` | 7.48 ± 0.06 | 7.47 ± 0.02 | 6.65 ± 0.15 | 6.81 ± 0.14 |

Main effects on held-out turns:
- pretraining: `enc-dino` − none −0.08; `enc-dino-da` − none +0.20;
- target: `act-3d` − `act` = −0.18, −0.39 and +0.16 by encoder (mean −0.14);
- interaction: (`enc-dino-da` − none) × (`act-3d` − `act`) = +0.34 ± ~0.30.

Every effect lies within about 2 SE. Held-out-only, 3 seeds: #1 6.53 ± 0.06, #5 6.36 ± 0.05, #6 6.54 ±
0.07 (#3 6.42, seed 0). Pretraining (#5 − #1) −0.17 ± 0.08 and target (#6 − #5) +0.18 ± 0.09: each about
2 SE and under 0.2 turns (3%).

**Evidence: representation analysis** (linear probes fitted on training-shape data, R² on held-out data;
probes are 3-seed means, the summary readout is seed 0; [[plans/Results Inspection]] R):

| Features | Object position | Spin (4θ) | Spin (2θ) | Object − fingertips | Agreement (cos) | Summary readout R² |
| --- | --- | --- | --- | --- | --- | --- |
| student observation alone (joints, touch, targets) | 0.750 | 0.622 | 0.144 | 0.907 | – | 0.770 |
| depth policy's 3D summary | 0.786 | 0.583 | 0.108 | 0.906 | 1 | 1 |
| depth summary + observation | 0.827 | 0.656 | 0.151 | 0.939 | – | – |
| #1 none, `act` | 0.842 | 0.690 | 0.171 | 0.930 | −0.01 | 0.775 |
| #2 none, `act-3d` | 0.843 | 0.683 | 0.160 | 0.936 | 0.81 | 0.720 (fit 0.950) |
| #3 `enc-dino`, `act` | 0.821 | 0.676 | 0.174 | 0.917 | −0.00 | 0.766 |
| #4 `enc-dino`, `act-3d` | 0.829 | 0.670 | 0.158 | 0.931 | 0.81 | 0.720 (fit 0.951) |
| #5 `enc-dino-da`, `act` | 0.823 | 0.676 | 0.172 | 0.918 | −0.00 | 0.767 |
| #6 `enc-dino-da`, `act-3d` | 0.828 | 0.672 | 0.159 | 0.931 | 0.81 | 0.721 (fit 0.951) |
| #7 / #8 `enc-dino-da` frozen, `act` / `act-3d` (seed 0) | 0.854 / 0.852 | 0.709 / 0.688 | 0.168 / 0.154 | 0.934 / 0.939 | −0.03 / 0.81 | 0.775 / 0.721 |
| `enc-dino` frozen, `act` / `act-3d` (seed 0) † | 0.852 / 0.854 | 0.700 / 0.691 | 0.170 / 0.154 | 0.933 / 0.939 | −0.03 / 0.81 | 0.774 / 0.720 |
| random ViT-Tiny frozen, `act` / `act-3d` (seed 0) † | 0.849 / 0.855 | 0.706 / 0.687 | 0.165 / 0.145 | 0.932 / 0.940 | −0.02 / 0.80 | 0.772 / 0.716 |
| ViT-S `enc-dino-da-vits`, `act` (seed 0) † | 0.823 | 0.668 | 0.170 | 0.916 | 0.01 | 0.764 |
| E1 / E5, expert labels (seed 0) | 0.841 / 0.854 | 0.675 / 0.669 | 0.139 / 0.154 | 0.889 / 0.894 | −0.02 | 0.721 / 0.723 |
| #10 point-cloud control (PointNet output only) | 0.725 | 0.549 | 0.105 | 0.895 | −0.01 | 0.977 |
| #10 PointNet output + observation | 0.797 | 0.647 | 0.151 | 0.931 | – | – |

The full orientation (rot6) is 0.04–0.07 for every row (see the settings check). The RGB rows' fused
vector contains the observation; the depth summary and PointNet rows do not (hence the "+ observation"
row).

**Verdict: answered on clean frames.**
- Neither distillation source changes turns. The precision is ±0.3–0.4 turns (about ±5%) per effect.
- The mechanism is clear:
  1. `act-3d` does what it asks for. The fused vector's cosine to the summary is 0.81 on held-out data
     (0.96 on training data), against about 0 for `act`.
  2. It adds no object information. Object position and spin probes are equal between `act` and
     `act-3d` in every encoder (±0.01).
  3. The summary has little to give.
     - A linear readout from the student observation alone (joints, touch, previous targets) predicts
       77% of the summary's variance on held-out shapes. The summary is mostly the hand's own
       configuration and contacts.
     - Given the observation, the summary adds only a little object information: position 0.750 → 0.827,
       spin 0.622 → 0.656.
     - The `act` students' fused vectors already hold as much (position 0.82–0.85, spin 0.68–0.71) without
       being asked.
  4. `act-3d` fits the rest of the summary only on training shapes. Its readout of the summary is 0.95 on
     training shapes and 0.72 on held-out shapes, below the observation-alone baseline (0.77). The
     summary's object-specific 23% is learned in a shape-specific way and does not transfer.
  5. The Paper Plan's reading: "if turns improve without the probe, the summary shapes behavior". Here
     neither improves, because the depth policy's internal state is not richer in object geometry than
     what the students learn from images and touch.

**Why pretraining does nothing on clean frames.**
- With fixed colours and one camera, a ViT-Tiny trained from scratch on 640 k frames learns what it needs.
  The probe gives the no-pretraining students the highest object-position R² (0.842).
- Even a frozen random ViT-Tiny does as well, in turns and in probes (Exp 3).
- Pretraining matters only when the task is harder: under noise (B) and on expert labels (C).

**Interaction: nothing to interact on depth labels.** The interaction is testable on expert labels; see C.

**Gap.** The noise-robustness cost of `act-3d` (B) rests on one training seed of #5 and #6. Persistent
masks reproduce it on a fresh set of masks, not on a new training seed. A second training seed under 3
noise conditions would cost 6 evals, about $0.60.

## Experiment 3: frozen or fine-tuned encoder?

**Purpose.**
- Do the pretrained features already hold what control needs?
- Does fine-tuning cost generalization?
- Where is the 3D summary learned?

**Evidence** (turns; frozen cells 1 seed, fine-tuned cells 3-seed means with held-out-only as in Exp 1):

| Encoder | Training | `act`: all / held-out-only | `act-3d`: all / held-out-only |
| --- | --- | --- | --- |
| `enc-dino-da` | fine-tuned (#5, #6) | 7.48 / 6.36 | 7.47 / 6.54 |
| `enc-dino-da` | frozen (#7, #8) | 7.36 / 6.44 | 7.32 / – |
| `enc-dino` | fine-tuned (#3, #4; held-out-only seed 0) | 7.37 / 6.42 | 7.34 / – |
| `enc-dino` | frozen † | 7.41 / 6.59 | 7.38 / 6.56 |
| none: random weights | trained from scratch (#1, #2) | 7.56 / 6.53 | 7.37 / – |
| random weights | frozen † | 7.45 / 6.74 | 7.16 / 6.55 |

All 12 cells lie within 0.40 turns on all shapes (7.16–7.56) and 0.38 on held-out shapes (6.36–6.74),
about 2 SE for a single-seed cell. Policy probes (held-out R², object position / spin 4θ): #7 0.854 /
0.709; frozen `enc-dino` `act` 0.852 / 0.700; frozen random `act` 0.849 / 0.706; #1 0.842 / 0.690.

Encoder-only probes (pretraining images; R² on held-out shapes):

| Encoder | Position | Spin (4θ) | Object − fingertips |
| --- | --- | --- | --- |
| random ViT-Tiny | 0.273 | 0.327 | 0.194 |
| random ViT-Small | 0.353 | 0.388 | 0.270 |
| `enc-dino` (ViT-Tiny) | 0.731 | 0.669 | 0.669 |
| `enc-dino-da` (ViT-Tiny) | 0.688 | 0.642 | 0.618 |
| `enc-dino-da-vits` (ViT-Small) | 0.737 | 0.708 | 0.695 |

The pretrained encoders alone, with no joints or touch, read the object's position and spin almost as
well as the student observation (0.750 / 0.622), and far better than random weights. Adding Depth
Anything's features to DINOv2's does not add linearly readable 3D object information here (0.688 vs
0.731).

**Verdict: answered (null), 1 seed.**
- Frozen equals fine-tuned for every encoder, under both targets. Fine-tuning does not cost
  generalization: frozen minus fine-tuned on held-out-only is +0.08 (`enc-dino-da`), +0.17 (`enc-dino`)
  and +0.21 (random weights) under `act`, all within noise.
- **Control on clean frames does not need pretrained features.** Read alone, a random ViT-Tiny's features
  give object position at R² 0.27, against 0.69–0.73 for the pretrained encoders. Frozen inside a policy,
  it gives the same turns and the same fused-vector probes (position 0.849, spin 0.706) as frozen
  `enc-dino` or `enc-dino-da`. The trained fusion over its patch tokens, with joints and touch, recovers
  what control needs.
- So the pretrained features do hold the object geometry (the encoder probes), but so, once the fusion
  is trained, does a random encoder. Pretraining pays off only under noise (B) and on expert labels (C);
  frozen random encoders were not tested there.
- `act-3d` does not help in any setting, so "where the summary is learned" has no effect to locate.

## Experiment 4: sensitivity to the camera's position

**Purpose.** Measure degradation under camera shifts, and whether RGB is more fragile than depth.

**Evidence** (turns, all shapes, 1 seed):

| Policy | Clean | 1 cm | 2 cm | 4 cm | 2° | 5° | 10° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| depth policy (trained with 1 cm per-env calibration noise) | 7.75 | 6.45 | 3.93 | 1.73 | 6.81 | 3.44 | 1.30 |
| #1 none, `act` | 7.54 | 5.49 | 2.21 | 1.00 | 4.08 | 1.23 | 0.53 |
| #5 `enc-dino-da`, `act` | 7.38 | 5.22 | 2.96 | 1.16 | 4.30 | 1.48 | 1.05 |
| #6 `enc-dino-da`, `act-3d` | 7.48 | 5.08 | 2.18 | 0.98 | 4.13 | 1.54 | 0.63 |
| RGB #1–#6 (range), trained at the exact pose | 7.09–7.54 | 4.63–5.49 | 2.01–2.96 | 0.59–1.16 | 3.46–4.30 | 0.87–1.54 | 0.39–1.05 |
| **#5-jitter**: #5's recipe, camera jittered N(0, 1 cm) per env in training † | 7.29 | **7.00** | **5.76** | 2.27 | 6.74 | 3.38 | 1.12 |

**Settings check.**
- The depth camera is physically moved while its calibrated pose is kept, as for a bumped camera. The
  RGB camera moves with the same random directions (`shift_seed`).
- The protocol is correct. S1 was the confound:
  - The depth policy saw the equivalent of a ~1 cm shift in every training env (per-env calibration
    noise in x and y).
  - The RGB students were trained at one exact pose.
  - A 2° turn moves the scene about 1.7 cm at the hand (about 0.5 m away), so the depth policy's
    tolerance of 2° comes from the same training noise.
- #5-jitter removes it. `paired-data-jitter-v1` re-records `paired-data-v1` with the policy camera moved
  by N(0, 1 cm) in x and y per env (`cameras.jitter_m=0.01`; measured offset 1.26 cm mean, 3.93 cm max,
  against upstream's 1.23 / 3.18 cm). Training and evaluation are otherwise unchanged.

**Verdict: answered.**
- Every policy collapses by 4 cm or 10°, and encoders don't help.
- **RGB's extra fragility was S1, not the modality.** Trained with the same 1 cm jitter, #5 matches the
  depth policy at 2°, 5° and 10° and beats it at 1 cm (+0.55, about 2 SE) and 2 cm (+1.83, about 6 SE).
  The jitter costs nothing on clean frames: 7.29 on all shapes and 6.65 held-out-only, against #5's 7.38
  and 6.28.
- 1 seed, one cell (#5).

## Experiment 5: a larger encoder

**Evidence** (turns; ViT-Tiny rows are 3-seed means, ViT-S rows 1 seed):

| Encoder | Target | All | Training | Held-out (all-shape eval) | Held-out-only |
| --- | --- | --- | --- | --- | --- |
| ViT-Tiny `enc-dino-da` (#5) | `act` | 7.48 | 7.75 | 6.65 | 6.36 |
| ViT-S `enc-dino-da-vits` † | `act` | 7.58 | 7.82 | 6.86 | 6.41 |
| ViT-Tiny `enc-dino-da` (#6) | `act-3d` | 7.47 | 7.69 | 6.81 | 6.54 |
| ViT-S `enc-dino-da-vits` (#9) | `act-3d` | 7.32 | 7.51 | 6.75 | – |

Probes (held-out R², position / spin 4θ): ViT-S `act` 0.823 / 0.668, #5 0.823 / 0.676.

**Verdict: answered (null), 1 seed per ViT-S cell.** Under both targets ViT-S is within noise of
ViT-Tiny. The plan's reading, "if the larger encoder narrows the gap", presumed an RGB gap on held-out
shapes. There is none (Exp 1). On training shapes, the gap to the depth policy (8.08) does not narrow with
ViT-S (7.82 and 7.51).

## A: the depth policy at the students' budget

The depth policy's early checkpoints give 3.93 turns (iteration 50) and 3.78 (iteration 100), at about
the students' 12 M samples, and 4.89 at iteration 250 (all shapes). The final policy gets 7.75.

**Verdict: answered as a measurement.** "Copying the expert is hard" remains confounded with "upstream's
recipe is slow" (S4): E1 copies the expert with our recipe at the same budget and reaches 7.18 (3 seeds).

## C: expert labels (E1, E5, E10)

**Purpose.** Does pretraining matter when the imitation target is harder? (E5 − E1 against #5 − #1.)
And how do the modalities compare on the same expert data (E10)?

**Evidence** (turns; E1 and E5 3 seeds, mean ± SE over seeds; E10 1 seed):

| | All shapes | Training | Held-out (all-shape eval) | Held-out-only |
| --- | --- | --- | --- | --- |
| E1 none, expert labels | 7.18 ± 0.06 | 7.45 ± 0.06 | 6.35 ± 0.13 | 6.07 ± 0.06 (5.99 / 6.02 / 6.19) |
| E5 `enc-dino-da`, expert labels | 8.26 ± 0.12 | 8.63 ± 0.19 | 7.13 ± 0.12 | 6.62 ± 0.07 (6.63 / 6.74 / 6.50) |
| E5 − E1 | **+1.08 ± 0.13** | +1.18 ± 0.20 | +0.78 ± 0.18 | **+0.55 ± 0.09** |
| #5 − #1, depth labels (3 seeds) | −0.08 | −0.11 | +0.03 | −0.17 ± 0.08 |
| E10 point-cloud control, expert labels: unclamped / ±5 clamp † | 5.69 / 5.68 | 5.93 / 5.88 | 4.97 / 5.07 | 4.62 / 4.83 |

**Verdict: answered (3 seeds).**
- "Pretraining matters when the target is harder" holds. E5 − E1 is +1.08 turns on all shapes and +0.55
  on held-out shapes: 8 and 6 SE over seeds (6.6 and 3.4 SE even with the per-evaluation episode SE),
  positive in every seed. On depth labels the same contrast is −0.08 and −0.17.
- Copying the expert needs the pretrained encoder; copying the depth policy does not.
- Most of E5's gain is on training shapes (8.63 against the depth policy's 8.08). On held-out shapes it
  is +0.67 over the depth policy, the best expert-label student there; E1 is barely above it (6.07).

**The held-out BC anomaly** (expert-label students: val BC 0.11; held-out BC 2.53–2.65 for E1 and
1.91–2.23 for E5 across the 3 seeds, rising with epochs):
- Not explained by the arm actions, the plan's hypothesis. The largest per-dimension errors are hand
  joints (dims 15, 16, 19, 20, whose expert sigma is 0.08–0.29).
- Concentrated on obj14 (3.5–3.8) and obj12 (2.1–3.4).
- Specific to expert labels. Depth-label students have held-out BC ≈ val BC (0.053 vs 0.047).
- **Not the dead touch sensor.** It fires in only 0.5% of held-out samples. BC on those is higher (4.5
  and 3.2), but resetting the sensor leaves the mean unchanged (2.654 and 1.912).
- **Not the episode stage.** BC is 1.9–2.8 (E1) and 1.5–2.1 (E5) in every step bin from 0 to 500; on val
  it is 0.09–0.25.
- **Reading: a real generalization gap in copying a privileged teacher.**
  - The expert acts on simulator state (object pose, velocity, shape), and its actions on new shapes
    follow from that state in ways the students cannot infer from 12 training shapes.
  - The depth policy is itself a function of the same kind of observation as the students, so copying it
    transfers.
  - Closed loop is not hurt to match: E5 is still the best policy on held-out shapes. BC on the expert's
    states is not the students' own states.

**E10** (point-cloud control on expert labels):
- Unclamped, its held-out BC is 280 on average (median 0.72). On obj14 and obj12 its inputs reach \|z\| =
  1e5 and its action means reach 206 (S2). With the dead touch input reset, BC is 1.36.
- Retrained with the ±5 clamp (`policy.obs_clamp=5`) †: held-out BC 1.18 (median 0.74), below the RGB
  students' 1.9–2.7, but val BC 0.36, three times theirs (0.11).
- Its turns do not move: 5.68 on all shapes (5.69 before), 4.83 held-out-only (4.62; +0.21, about 1 SE).
  It stays the worst policy.
- So the E10 result is not the broken normalizer. At the students' budget the point-cloud control fits
  the expert less well and drives worse (5.68 against E1's 7.18 and E5's 8.26). On depth labels the same
  control is closer to the RGB students (6.74–6.81 against 7.37–7.56 on all shapes). 1 seed.

## B: perception noise

**Purpose.** Which sensor tolerates realistic corruption better, under masks shared by both sensors?

**N1: does each condition change each sensor's input as intended?**
- Setup: 64 envs, the depth policy driving clean episodes, probed at steps 10–350, 384 frames per
  condition.
- The same frame, and the same mask geometry, goes to both sensors.

| Condition | Object pixels lost | Cloud points (of 512) | Object coverage (1 cm) | Chamfer clean→noisy (mm) | RGB PSNR (dB) | Depth policy action change | #5 action change | Closed-loop turns: depth / #5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 0 | 512 | 1.00 | 0.0 | – | 0 | 0 | 7.75 / 7.38 |
| blobs 10 / 30 / 50% | 10 / 30 / 50% | 512 / 507 / 408 | 0.98 / 0.91 / 0.80 | 1.3 / 3.3 / 5.8 | 17.1 / 12.3 / 10.0 | 0.05 / 0.12 / 0.21 | 0.66 / 1.03 / 1.13 | 7.78 / 7.67 / 7.30 // 6.01 / 4.26 / 3.46 |
| dropout 10 / 30 / 50 / 80 / 95% | 10 / 30 / 51 / 80 / 95% | 512 / 512 / 408 / 164 / 41 | 1.00 / 1.00 / 0.99 / 0.85 / 0.40 | 1.0 / 1.9 / 3.3 / 7.3 / 16.5 | 15.5 / 10.8 / 8.6 / 6.5 / 5.8 | 0.04 / 0.05 / 0.09 / 0.22 / 0.56 | 0.49 / 0.92 / 1.08 / 1.17 / 1.05 | 7.71 / 7.85 / 8.05 / 7.22 / 4.18 // 6.51 / 3.92 / 2.94 / 2.82 / 2.90 |
| occlusion 10 / 30 / 50% | 21 / 73 / 93% | 486 / 244 / 89 | 0.83 / 0.31 / 0.09 | 7 / 49 / 93 | 17.3 / 12.4 / 10.0 | 0.24 / 0.91 / 1.38 | 0.41 / 0.83 / 0.99 | 6.40 / 2.15 / 0.58 // 6.58 / 4.81 / 3.33 |
| own sensor 1 / 2 / 3 | depth: 8 / 15 / 31% (edges) | 512 / 512 / 450 | 1.00 / 0.99 / 0.93 | 2.9 / 4.3 / 7.5 | RGB: 28.2 / 19.8 / 15.0 | 0.07 / 0.12 / 0.28 | 0.10 / 0.31 / 0.70 | 7.85 / 7.62 / 6.09 // 7.36 / 6.96 / 5.05 |
| object hidden (new) | 100% | 509 | 0.06 | 6.8 | 21.3 | 0.45 (0.06 at step 10) | 0.34 | 0.76 / 6.17 (leaks; see below) |
| blind (new) | 100% | 0 (robot points only) | 0 | – | 5.5 | 1.56 | 0.93 | 0.27 / 2.69 |

Reference: the clean-frame gap between a student's action and the depth policy's is 0.19–0.21 (the BC
error, as an L2 distance). The depth policy's action norm is 3.24.

**Settings verdict: the conditions are correct.**
- The pixels lost match each nominal level on both sensors. The object's share lost is the same on both
  (e.g. blobs 30%: 30.0% depth, 29.9% RGB).
- Occlusion hides more of the object than its area: 21/73/93% for 10/30/50% of the view, because the
  object sits at the view's centre.
- The depth fix holds. Lost pixels never reach the cloud, and short clouds repeat real points.

**Closed loop under each condition** (turns, all shapes, seed 0, fresh mask every frame; "own noise" is
each sensor's own noise model at levels 1 / 2 / 3):

| Policy | Clean | Blobs 10 / 30 / 50% | Occlusion 10 / 30 / 50% | Own noise 1 / 2 / 3 | Dropout 10 / 30 / 50 / 80 / 95% |
| --- | --- | --- | --- | --- | --- |
| depth policy | 7.75 | 7.78 / 7.67 / 7.30 | 6.40 / 2.15 / 0.58 | 7.85 / 7.62 / 6.09 | 7.71 / 7.85 / 8.05 / 7.22 / 4.18 |
| #1 none, `act` | 7.54 | 4.95 / 1.09 / 0.53 | 6.29 / 2.48 / 1.17 | 7.58 / 6.79 / 4.44 | 5.41 / 0.82 / 0.30 / 0.14 / 0.13 |
| #2 none, `act-3d` | 7.48 | 3.64 / 0.26 / 0.16 | 5.64 / 2.17 / 0.42 | 7.60 / 7.25 / 4.63 | 5.35 / 0.59 / 0.19 / 0.12 / 0.05 |
| #3 `enc-dino`, `act` | 7.37 | 6.24 / 4.10 / 2.83 | 6.45 / 4.19 / 2.66 | 7.26 / 6.69 / 3.73 | 6.56 / 3.19 / 1.58 / 0.61 / 0.69 |
| #4 `enc-dino`, `act-3d` | 7.09 | 4.46 / 1.37 / 1.08 | 6.24 / 3.59 / 1.96 | 7.47 / 6.67 / 4.05 | 6.15 / 2.55 / 1.59 / 0.68 / 0.63 |
| #5 `enc-dino-da`, `act` | 7.38 | 6.01 / 4.26 / 3.46 | 6.58 / 4.81 / 3.33 | 7.36 / 6.96 / 5.05 | 6.51 / 3.92 / 2.94 / 2.82 / 2.90 |
| #6 `enc-dino-da`, `act-3d` | 7.48 | 5.21 / 2.37 / 2.06 | 6.32 / 2.74 / 1.76 | 7.38 / 6.83 / 4.47 | 6.17 / 3.48 / 2.34 / 1.84 / 1.87 |
| E1 none, expert labels | 7.30 | 6.67 / 3.13 / 0.91 | 5.91 / 1.93 / 0.43 | 7.39 / 7.18 / 4.76 | 6.16 / 2.77 / 1.13 / 0.24 / 0.19 |
| E5 `enc-dino-da`, expert labels | 8.50 | 7.26 / 3.80 / 1.93 | 6.95 / 2.14 / 0.61 | 8.43 / 7.46 / 4.82 | 6.81 / 3.48 / 1.83 / 0.72 / 0.60 |
| E10 point-cloud control, expert labels | 5.69 | 5.62 / 5.48 / 5.71 | 5.12 / 3.09 / 1.62 | 6.00 / 5.72 / 5.35 | 5.88 / 5.88 / 5.63 / 5.74 / 5.05 |

**Persistent masks** † (one mask per episode, redrawn at reset; `noise.persistent=true`), against the
fresh-per-frame masks above (turns, all shapes, seed-0 policies):

| Policy | Masks | Blobs 10 / 30 / 50% | Dropout 10 / 30 / 50 / 80 / 95% |
| --- | --- | --- | --- |
| depth policy | per frame | 7.78 / 7.67 / 7.30 | 7.71 / 7.85 / 8.05 / 7.22 / 4.18 |
| | persistent | 7.58 / 7.51 / 7.10 | 7.81 / 7.64 / 7.75 / 7.06 / 4.04 |
| #1 none, `act` | per frame | 4.95 / 1.09 / 0.53 | 5.41 / 0.82 / 0.30 / 0.14 / 0.13 |
| | persistent | 4.25 / 0.99 / 0.54 | 5.27 / 1.08 / 0.37 / 0.13 / 0.14 |
| #5 `enc-dino-da`, `act` | per frame | 6.01 / 4.26 / 3.46 | 6.51 / 3.92 / 2.94 / 2.82 / 2.90 |
| | persistent | 5.49 / 3.49 / 2.70 | 6.24 / 3.56 / 2.51 / 2.09 / 2.46 |
| #6 `enc-dino-da`, `act-3d` | per frame | 5.21 / 2.37 / 2.06 | 6.17 / 3.48 / 2.34 / 1.84 / 1.87 |
| | persistent | 4.04 / 1.64 / 1.32 | 5.94 / 2.65 / 1.86 / 1.27 / 1.38 |

- The depth policy loses at most 0.30 turns (4%) when the masks persist.
- RGB loses more: under blobs 10 / 30 / 50%, #5 loses 9 / 18 / 22% and #6 22 / 31 / 36%; #1 loses 14% at
  10% and is near 0 above. Under dropout, #5 loses 4–26% and #6 4–31%.
- The ranking holds: the depth policy far ahead, #5 the best RGB policy at every level, #6 above #1
  except at 10% blobs (4.04 vs 4.25).

**Reading.**
1. **Equal pixel damage is not equal input damage.**
   - A point cloud is a set. Random or clustered pixel loss thins it, and farthest-point sampling over
     the ~800 in-box points rebuilds nearly the same 512-point cloud. Coverage stays ≥ 0.85 until 80%
     dropout.
   - The same mask blacks out image pixels, a large shift in input statistics (PSNR 6–17 dB).
   - So the depth policy's tolerance of holes and dropout is real, but it is a property of the
     representation. It is not a fair stressor of "3D understanding".
   - At the 10% level, the RGB students' action change (0.4–0.7) is already 2–3.5× their BC error.
2. **What breaks the depth policy is losing the object, not holes in it.**
   - At 95% dropout its single-frame action change is 0.56 (fresh mask every frame), and it keeps 54% of
     its turns (4.18).
   - With the object hidden the change is smaller (0.45, the same every frame), yet it keeps only 10%
     (0.76).
   - Actions are relative joint-target increments with a 0.8 moving average, so a persistent bias
     integrates into the fingers' targets while uncorrelated errors average out.
   - But holding blobs and dropout fixed for a whole episode changes it by at most 0.30 turns: a
     persistent hole still leaves a nearly unchanged cloud. The object's absence is the bias it cannot
     recover from.
   - So the fresh per-frame draw did not favour the depth policy (S5 refuted). If anything it was kinder
     to RGB.
3. **The earlier object-hidden discrepancy is resolved.** The smoke probe read only step 10, before the
   policy relies on the object (action change 0.06). From step 40 on, the change is 0.45–0.58.
4. **Pretrained encoders degrade gracefully.**
   - #5's fused vector keeps cosine 0.74 at 30% blobs against 0.64 for #1. Its action change is 1.03
     against 1.42.
   - #5 also has a usable blind fallback: 2.69 turns with a black image, against 0.14 for #1 and 0.27
     for the depth policy.
   - Much of `enc-dino-da`'s robustness at heavy noise is that fallback: at 95% dropout it gets 2.90,
     the same as blind.
5. **`act-3d` costs robustness: its actions move more under every image corruption.**
   - Action change, #6 against #5: occlusion 30% 0.94 vs 0.83; blobs 30% 1.18 vs 1.03. The same holds
     for #2/#1 and #4/#3.
   - Its fused vector also moves 1.3–2.7× more (1 − cos) under blobs, dropout, RGB sensor noise and
     blindness. Under occlusion it moves no more with a pretrained encoder (1.0×), yet the actions still
     move more.
   - So both the fused vector and the action head are more sensitive. A plausible cause: the summary
     target pulls the fused vector toward a quantity the image predicts only partly. Not tested further.

**N2: why occlusion breaks the depth policy** (occlusion 30%, 500 episodes, binned by the share of the
object's in-box pixels that the episode's rectangle hides):

| Share hidden | Depth policy | #1 none, `act` | #5 `enc-dino-da`, `act` | E5 expert labels |
| --- | --- | --- | --- | --- |
| < 10% (n ≈ 38) | 6.75 | 5.03 | 6.01 | 5.81 |
| 10–40% | 4.82 | 3.37 | 6.35 | 5.06 |
| 40–70% | 3.18 | 3.51 | 5.30 | 3.47 |
| 70–95% | 2.63 | 2.08 | 4.74 | 2.23 |
| > 95% (n ≈ 245) | **0.64** | 1.82 | **3.76** | 0.90 |

- **Confirmed: the depth policy fails exactly when the object's points vanish.**
- #5 keeps 3.76 turns with the object fully hidden.
- #1 is weak even with little of the object hidden (5.03). The occluder corrupts the image even when it
  misses the object.
- About half the episodes at 30% hide over 95% of the object, so "occlusion 30%" is mostly an
  object-removal test.

**Vision removed** (closed loop, all shapes, turns):

| Policy | Clean | Blind (no image / no camera points) | Object hidden (object pixels removed) |
| --- | --- | --- | --- |
| depth policy | 7.75 | 0.27 | 0.76 |
| #1 none, `act` | 7.54 | 0.14 | 5.15 (leaks) |
| #5 `enc-dino-da`, `act` | 7.38 | 2.69 | 6.17 (leaks) |
| E1 | 7.30 | 0.17 | 1.27 (leaks) |
| E5 | 8.50 | 1.10 | 4.74 (leaks) |
| #10 point-cloud control | 6.74 | 0.36 | **3.25** |
| E10 | 5.69 | 0.95 | 2.60 |

- Every policy depends on vision. Touch and joints alone sustain at most 2.7 turns.
- On point clouds, the comparison is clean: the depth policy gets 0.76 with the object removed, #10 gets
  3.25 and E10 2.60. Depending on the object's points this heavily is a trait of upstream's depth
  policy, not of the modality.
- Expert-label students depend on the object more than their depth-label twins: E1 1.27 against #1's
  5.15, under the same leak.

**Caveat: the RGB `object_hidden` condition leaks.**
- On the image, `object_hidden` paints the object's pixels black. The black region is the object's
  silhouette, so its outline still shows the object's pose against the grey floor and white fingertips.
- Upsampling the mask from the depth view also leaves a 1-pixel orange rim (`check_noise`
  `figures/object_hidden0.png`).
- For the depth policy, removed points leave only an empty region.
- So RGB-vs-depth under `object_hidden` overstates how little the RGB students need the object. The
  occlusion rectangles in N2 hide the object without a silhouette and are the clean comparison. There,
  #5 keeps 3.76 turns with over 95% of the object hidden, against the depth policy's 0.64.

**Verdict: answered, with a corrected reading.**
- "Depth tolerates holes far better" is true, holds with persistent masks, and is explained by the
  representation.
- "RGB with a pretrained encoder tolerates occlusion better" is true. It is explained by persistent
  object loss, which breaks the depth policy completely, and by the pretrained students' fallback.
- All one training seed. The gaps are 10–20 SE of episode noise and far beyond the training-seed spread.

**Gap.** One training seed per policy. Frozen random encoders and #5-jitter were not tested under noise.

## Overfitting check

**Answered.** Held-out BC falls every epoch (0.287 → 0.060). CRR at epoch 10 exceeds epoch 20 by 1.9 SE
(suggestive only).

## Follow-ups (run 2026-11-30)

The inspection proposed 7 follow-ups; all ran on 2026-11-30 (user-approved) and are folded into the
sections above (rows marked †). Every job exited 0 and is in GCS.

| # | What | Result | Section |
| --- | --- | --- | --- |
| 1 | Seeds 1–2 of E1 and E5, with held-out-only evals | Pretraining helps on expert labels in every seed: +1.08 all, +0.55 held-out | C |
| 2 | Held-out-only evals of seeds 1–2 of #1, #5, #6 | RGB 107–110% of the depth policy on held-out shapes, 3 seeds | Exp 1 |
| 3 | #5 retrained with 1 cm per-env camera jitter, then the 6 shifts | As robust as the depth policy; RGB's fragility was S1 | Exp 4 |
| 4 | #10 and E10 retrained with the ±5 clamp | Fixes E10's held-out BC (280 → 1.18), not its turns | C, S2 |
| 5 | `enc-dino` frozen and random frozen, × `act` / `act-3d` | A frozen random encoder matches pretrained ones | Exp 3 |
| 6 | Persistent blobs and dropout for the depth policy, #1, #5, #6 | The depth policy barely changes, RGB loses more; S5 refuted | B |
| 7 | ViT-S `act` | No gain | Exp 5 |

**Still open** (none changes a headline answer):
- One training seed for everything under noise (B) and camera shifts (Exp 4), the frozen and ViT-S cells,
  and the point-cloud controls.
- `act-3d`'s robustness cost on a second training seed of #5/#6 (6 evals, about $0.60).
- Frozen random encoders and #5-jitter under noise.

## Runs added by this inspection

All on `x4090` 2026-11-24/25, in GCS:
- `h_*`: held-out-only evaluations (11);
- `occl_*`: occlusion 30% with the occlusion log (4);
- `check_noise`: N1 (`artifacts/noise_probe.json`, `figures/`);
- `vis_*`: blind and object-hidden evaluations (14);
- `probe_*`, `probe3_*`, `probe4_*`: linear probes and summary readouts;
- `probe_encoder_*`: encoder probes;
- `bc_*`, `bc2_*`, `bc3_*`: BC breakdowns (by dimension and shape; dead inputs; episode step);
- `calib_*`: the depth policy with exact calibration (2).

Tools: `dml.stages.check_noise`, `dml.stages.check_bc`, probe kinds `pc`/`obs` and `with_obs`, noise kinds
`blind` and `object_hidden`, `evaluate.objects`, `evaluate.occlusion_log`, `evaluate.exact_calibration`,
`dml.report.inspection`.

Follow-ups, 2026-11-30 (`fa1`/`fa2`/`fb` until credit ran out, then `fa2`/`fa3`/`fc`), in GCS; each
`train_*` is followed by `eval_*` and `h_*` of the same name:
- `*-train_rgb_{none,dino-da}_act-expert_s{1,2}` and `*-bc_*-expert_s*`;
- `*-train_pc-control-clamp_act{,-expert}_s0` and `*-bc_pc-control-clamp_act-expert_s0`;
- `*-train_rgb_{dino,random}-frozen_{act,act-3d}_s0` and `*-train_rgb_dino-da-vits_act_s0`, each with `*-probe3_*`;
- `*-collect_paired-data-jitter-v1` (dataset `paired-data-jitter-v1`), `*-train_rgb_dino-da-jitter_act_s0` and
  `*-eval_cam_rgb_dino-da-jitter_act_s0_{shift1cm,shift2cm,shift4cm,turn2deg,turn5deg,turn10deg}`;
- `*-h_rgb_{none,dino-da}_act_s{1,2}`, `*-h_rgb_dino-da_act-3d_s{1,2}`;
- `*-pnoise_{depth-policy-v1,rgb_none_act,rgb_dino-da_act,rgb_dino-da_act-3d}_{blobs0-2,dropout0-4}`.

`python -m dml.report.inspection <dir>` builds every evaluation table above from a mirror of these runs.
