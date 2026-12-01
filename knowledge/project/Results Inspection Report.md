# Results Inspection Report

Date: 2026-11-25; follow-ups 2026-11-30 (results at the end). Plan: [[plans/Results Inspection]] (approved 2026-11-24). Questions:
[[project/Paper Plan]]. Earlier results: [[project/Current State]] and
[[plans/Noise and Expert-Label Experiments]].

Every number below comes from a run in GCS (`gs://dml-final-512920-mlinfra/in-hand-rotation/experiments/`).
`python -m dml.report.inspection <dir>` rebuilds the evaluation tables from downloaded `metrics.json` and
`episodes.jsonl` files.

## Verdicts at a glance

| Question | Verdict | One line |
| --- | --- | --- |
| Exp 1: can RGB match depth? | **Answered: yes on held-out shapes** | On held-out shapes (500 episodes each), every RGB student gets 6.28–6.63 turns against the depth policy's 5.95 ± 0.20 (106–111%); 3-seed means 6.36–6.55 (107–110%). On training shapes RGB gets 94–97% of it. The expected pattern (a wider gap on held-out shapes) is reversed. The depth side's calibration noise does not explain it (6.10 with exact calibration). |
| Exp 2: what does each distillation add? | **Answered on clean frames (null); mechanism answered** | Neither pretraining nor `act-3d` changes turns on clean frames (3 seeds, every effect within ±0.4 turns). `act-3d` aligns the fused vector with the 3D summary but adds no object information. 77% of the summary is predictable from joints and touch alone, and the RGB students already hold as much object information as summary plus observation. |
| Exp 2 interaction | **Answered (nothing to interact) on depth labels** | Both main effects are null. On expert labels, pretraining does help (C). |
| Exp 3: frozen or fine-tuned? | **Answered (null), 1 seed** | Frozen ≈ fine-tuned, and a frozen *random* ViT-Tiny does as well as frozen `enc-dino` or `enc-dino-da` (7.16–7.45 turns all shapes, 6.44–6.74 held-out). On clean frames with depth labels, pretrained features are not needed. |
| Exp 4: camera shifts | **Answered: RGB's extra fragility was the training-noise confound** | Everything collapses by 4 cm or 10°. #5 retrained with the depth policy's 1 cm per-env jitter matches it at 2°, 5° and 10° and beats it at 1 and 2 cm (7.00 vs 6.45; 5.76 vs 3.93), at no clean cost (1 seed). |
| Exp 5: larger encoder | **Answered (null), 1 seed** | ViT-S gives no gain under either target (`act`: 7.58 all, 6.41 held-out, against ViT-Tiny's 7.48 / 6.36). The question assumed an RGB gap on held-out shapes, which does not exist. |
| A: depth policy at the students' budget | **Answered as a measurement; interpretation confounded** | 3.8–3.9 turns at the students' 12 M samples, against 7.30 for E1 copying the same expert with our recipe; it compares two recipes (S4). |
| C: expert labels | **Answered (3 seeds)** | Pretraining helps on expert labels: E5 − E1 = +1.09 turns overall (6.7 SE) and +0.56 on held-out shapes (3.4 SE), against −0.17 on depth labels. With the ±5 clamp, E10's held-out BC falls to 1.18 but its closed loop is unchanged (5.68 all, 4.83 held-out): the point-cloud control is the weakest copier of the expert at this budget. The RGB students' held-out BC anomaly is a real generalization gap in copying a privileged teacher, not a bug. |
| B: perception noise | **Answered, with corrected reading** | The conditions do change both sensors' inputs as specified (N1). Equal pixel damage is not equal input damage: dropout and blobs thin a point set but corrupt an image. Persistent (per-episode) masks change the depth policy by at most 4% and cost RGB more, so fresh-per-frame masks did not favour the depth policy (S5 refuted). |
| Vision removed (new) | **Answered** | All policies need vision (blind: 0.1–2.7 turns). Hiding only the object collapses the depth policy (0.76 turns). The point-cloud control on the same input keeps 3.25, so this dependence comes from upstream's training, not from the modality. |
| Overfitting check | **Answered** | No BC overfitting. CRR at epoch 10 exceeds epoch 20 by 1.9 SE (suggestive only). |

## Standard of evidence

- **Main metric:** turns per episode on the 4 held-out shapes ([[decisions/0011 Success and the main metric]]).
  - The new held-out-only evaluations (`h_*`: 500 episodes on the held-out shapes) give SE ≈ 0.20 turns.
  - The earlier all-shape evaluations give SE ≈ 0.20 overall and ≈ 0.40 on their ~123 held-out episodes.
- **Seeds:** Experiment 2 has 3 seeds. Its seed spread on held-out turns is SD 0.14–0.33, a 3-seed SE of
  0.08–0.19. Everything else is 1 seed, where training-seed spread (SD up to ~0.3 turns) is not in the SE.
  A single-seed gap counts only beyond about 0.6 turns, or ~65 CRR.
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
| S2: the point-cloud control lacks the ±5 input clamp | **Confirmed; it matters only on expert-driven held-out data** | `PointCloudPolicy.normalize` has no clamp. On depth-driven data the largest input is \|z\| = 21 and held-out BC is 0.090 (val 0.095). On expert-driven held-out data, inputs reach 1e5 and BC averages 280 (median 0.72). Resetting the one dead touch input brings it to 1.36. |
| S3: padding on clean frames | **Moot** | Clean frames always have ≥ 716 in-box points (median 807; 22,464 frames), so repeat padding never runs on them. Upstream also replaces padding points before PointNet (`fill_padding`). |
| S4: step A compares recipes | **Stands** (no new runs) | See A. |
| S5: masks differ between the sensors | **Same distribution; fresh draws every frame, which does not favour depth** (follow-up 6) | Shared-geometry IoU between the two sensors' masks: blobs 0.77–0.83, occlusion 0.93–0.97 (view resolution). Per-frame masks give uncorrelated errors, which relative control averages out; persistent ones accumulate (B). |
| Do blobs and dropout really change the point cloud? (your example) | **Yes, as specified, and the cloud barely changes** | Object pixels lost match the nominal level: dropout 9.8/29.8/50.5/80.0/94.9% (nominal 10/30/50/80/95), blobs 9.7/30.0/50.4%. After farthest-point sampling, object coverage within 1 cm stays 0.80–0.99 until 80% dropout. See N1. |
| Agreement metric (new) | **Flawed as planned; replaced** | Cosine between the fused vector and the summary needs shared coordinates. Only `act-3d` asks for them, so `act` scores about 0 whatever it holds (0.00 ± 0.02 measured). A linear readout of the summary replaces it. |
| Rotation probe target (new) | **Flawed as planned; replaced** | The full orientation (rot6) scores R² ≈ 0.05 for every representation, the student observation included. The shapes look the same every 90° or 180° about the spin axis. cos/sin of 2θ and 4θ (`spin_2x`, `spin_4x`) are the visible part. |
| Training data never exercises one touch sensor (new) | **Found; matters only for the unclamped control** | Touch sensor 16 (observation entry 60 in each of the 4 stacked frames) is constant on the training shapes in both paired datasets (std at the normalizer's floor). It fires in 0.5% of expert-driven held-out samples (1% on obj12 and obj14). Resetting it leaves the RGB students' held-out BC unchanged (2.654 → 2.654; 1.911 → 1.912). Other constant entries are constant by design: the zeroed arm joints and targets, and the spin axis. |
| Held-out paired sets are smaller recordings (new) | **Checked: no bias** | They recorded 80 rounds per env (`collect.frames=80`), against 2,500 for the training sets. I suspected early-episode states only, but their samples span steps 0–500 like the training sets. BC by step is flat (expert labels: 1.9–2.8 at every step bin for E1). |

## Experiment 1: can an RGB policy match the depth policy?

**Purpose.** Is the RGB-and-touch policy a substitute for the depth-and-touch policy? The Paper Plan
expected a large share of the depth policy's turns on training shapes and a wider gap on held-out shapes.

**Evidence** (turns; held-out-only evaluations, 500 episodes, SE ≈ 0.20):

| Policy | Held-out | % of depth | Success | Survival (s) | Tilt / drift / fall |
| --- | --- | --- | --- | --- | --- |
| expert (`expert-v2`, simulator state) | 8.77 | 147% | 70% | 39.4 | 0.28 / 0.11 / 0.00 |
| depth policy | 5.95 | 100% | 36% | 27.7 | 0.60 / 0.09 / 0.03 |
| #1 none, `act` | 6.44 | 108% | 42% | 30.0 | 0.53 / 0.01 / 0.05 |
| #3 `enc-dino`, `act` | 6.42 | 108% | 41% | 29.6 | 0.55 / 0.01 / 0.05 |
| #5 `enc-dino-da`, `act` | 6.28 | 106% | 38% | 29.2 | 0.58 / 0.01 / 0.04 |
| #6 `enc-dino-da`, `act-3d` | 6.51 | 109% | 41% | 30.3 | 0.55 / 0.01 / 0.05 |
| #7 `enc-dino-da` frozen, `act` | 6.44 | 108% | 41% | 29.9 | 0.55 / 0.01 / 0.06 |
| #10 point-cloud control, `act` | 5.87 | 99% | 36% | 28.0 | 0.57 / 0.01 / 0.07 |
| E5 `enc-dino-da`, `act`, expert labels | 6.63 | 111% | 42% | 30.2 | 0.55 / 0.00 / 0.05 |

On training shapes (all-shape evaluations, 3-seed means for #1–#6), the depth policy gets 8.08 turns.
RGB students get 7.60–7.86 (94–97%), and E5 gets 9.01 (112%).

**Verdict: answered.**
- On held-out shapes, the RGB students match the depth policy, at 106–111%. The difference is +0.3 to
  +0.7 turns, about 1–2.4 SE for a single comparison. It is consistent across six independent students.
- The two all-shape seeds of the depth policy gave 6.49 ± 0.30 on their held-out episodes. That is
  within noise of 5.95, so the RGB edge is small, but "RGB ≥ depth on held-out shapes" holds in both
  evaluations.

**Why the result differs from the expectation** (a wider gap on held-out shapes):
1. **The depth policy drops more on new shapes:** 8.08 → 5.95 (−26%), against 7.86 → 6.44 (−18%) for
   #1. Its held-out episodes end by tilt more often (0.60 against 0.53–0.58).
2. **Not S1.** The depth policy's points carry a ~1 cm per-env calibration error; the RGB camera is
   exact. With the true camera pose, the depth policy gets 6.10 ± 0.20 on held-out shapes, against 5.95.
   That is within noise and still below every RGB student.
3. **The students distil a smoothed version of the depth policy.** They are trained on its mean actions
   over 640 k states with a smaller BC error. N1 measures the clean-frame action gap between each
   student and the depth policy at 0.19–0.21, about 6% of the action norm (3.24).
4. **The point-cloud control (#10), trained exactly like the RGB students,** gets 5.87, the same as the
   depth policy. Our recipe on point clouds does not beat the depth policy; on images it does. So the RGB
   edge is not a recipe effect alone.
5. **The depth policy leans on the object's points more than any student.** With the object removed
   from its input, it gets 0.76 turns. #10, on the same point clouds, keeps 3.25. A policy that depends on
   the exact object geometry is plausibly hurt more by new geometry. This is consistent with the larger
   drop, but not proven.

**Gaps:**
- 1 seed for the held-out-only evaluations. Evaluating seeds 1–2 of #1/#5/#6 on held-out shapes would
  cost 6 evals, about 1.5 h, about $0.75.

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

Every effect lies within about 2 SE. Held-out-only (seed 0): #1 6.44, #3 6.42, #5 6.28, #6 6.51, all
within 0.23 of each other.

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
- Pretraining matters only when the task is harder: under noise (B) and on expert labels (C).

**Interaction: nothing to interact on depth labels.** The interaction is testable on expert labels; see C.

**Gaps:**
- The noise-robustness cost of `act-3d` (B) is one seed. A second seed of #5/#6 under 3 noise conditions
  would cost 6 evals, about $0.60.

## Experiment 3: frozen or fine-tuned encoder?

**Purpose.**
- Do the pretrained features already hold what control needs?
- Does fine-tuning cost generalization?
- Where is the 3D summary learned?

**Evidence** (turns, 1 seed):

| Cell | All | Training | Held-out (all-shape eval) | Held-out-only |
| --- | --- | --- | --- | --- |
| #5 `enc-dino-da`, `act`, fine-tuned (seed 0 / 3-seed mean) | 7.38 / 7.48 | – / 7.75 | – / 6.65 | 6.28 |
| #7 `enc-dino-da`, `act`, frozen | 7.36 | 7.49 | 6.96 | 6.44 |
| #6 `enc-dino-da`, `act-3d`, fine-tuned (3-seed mean) | 7.47 | 7.69 | 6.81 | 6.51 |
| #8 `enc-dino-da`, `act-3d`, frozen | 7.32 | 7.61 | 6.43 | – |

The probes for #7 (frozen) give the highest values of any policy: position 0.854, spin 0.709.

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

**Verdict: partly answered.**
- For `enc-dino-da`, frozen equals fine-tuned under both targets. Fine-tuning does not cost
  generalization: frozen is +0.16 on held-out-only, within noise.
- The pretrained features already hold the object geometry control needs. The encoder probes show it,
  and so does the frozen #7, whose fused vector carries the most object information of any policy.
- `act-3d` does not help in either setting, so "where the summary is learned" has no effect to locate.
- **Missing:** `enc-dino` frozen and the frozen random encoder (4 cells, about 3 h of training plus 4
  evals, about $2), and seeds.

## Experiment 4: sensitivity to the camera's position

**Purpose.** Measure degradation under camera shifts, and whether RGB is more fragile than depth.

**Evidence** (turns, all shapes, 1 seed):

| Policy | Clean | 1 cm | 2 cm | 4 cm | 2° | 5° | 10° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| depth policy | 7.75 | 6.45 | 3.93 | 1.73 | 6.81 | 3.44 | 1.30 |
| RGB #1–#6 (range) | 7.09–7.54 | 4.63–5.49 | 2.01–2.96 | 0.59–1.16 | 3.46–4.30 | 0.87–1.54 | 0.39–1.05 |

**Settings check.**
- The depth camera is physically moved while its calibrated pose is kept, as for a bumped camera. The
  RGB camera moves with the same random directions (`shift_seed`).
- The protocol is correct. S1 is the confound:
  - The depth policy saw the equivalent of a ~1 cm shift in every training env (per-env calibration
    noise in x and y).
  - The RGB students were trained at one exact pose.
  - A 2° turn moves the scene about 1.7 cm at the hand (about 0.5 m away), so the depth policy's
    tolerance of 2° comes from the same training noise.

**Verdict.**
- **The measurement is answered:** every policy collapses by 4 cm or 5°, and encoders don't help.
- **"RGB is more fragile" is not attributable to the modality.** It is the expected outcome of training
  one sensor with pose noise and the other without.

**Gap.** Retrain one RGB cell (#5) with per-env camera jitter matching upstream (N(0, 1 cm) in x and y),
then evaluate it at the 6 shifts. That is 1 training (~2.5 h) plus 7 evals (~2 h), about $2.30.

## Experiment 5: a larger encoder

**Evidence.**
- #9 (`enc-dino-da-vits`, `act-3d`) gets 7.32 all / 7.51 training / 6.75 held-out.
- #6 gets 7.47 / 7.69 / 6.81 (3-seed means).

**Verdict: answered (null), 1 seed.** The plan's reading, "if the larger encoder narrows the gap",
presumed an RGB gap on held-out shapes. There is none (Exp 1). On training shapes, the gap (−0.2 to −0.6
turns) does not narrow with ViT-S.

The `act` cell is missing (1 training plus 1 eval, ~$1.50). Low priority, since `act-3d` and `act` are
equal everywhere else.

## A: the depth policy at the students' budget

The depth policy's early checkpoints give 3.93 turns (iteration 50) and 3.78 (iteration 100), at about
the students' 12 M samples, and 4.89 at iteration 250 (all shapes). The final policy gets 7.75.

**Verdict: answered as a measurement.** "Copying the expert is hard" remains confounded with "upstream's
recipe is slow" (S4): E1 copies the expert with our recipe at the same budget and reaches 7.30.

## C: expert labels (E1, E5, E10)

**Purpose.** Does pretraining matter when the imitation target is harder? (E5 − E1 against #5 − #1.)
And how do the modalities compare on the same expert data (E10)?

**Evidence** (turns):

| | All shapes | Training | Held-out (all-shape eval) | Held-out-only |
| --- | --- | --- | --- | --- |
| E1 none, expert labels | 7.30 | 7.56 | 6.49 | 5.99 |
| E5 `enc-dino-da`, expert labels | 8.50 | 9.01 | 6.91 | 6.63 |
| E5 − E1 | **+1.20** (4.4 SE) | +1.45 | +0.42 | **+0.64** (2.3 SE) |
| #5 − #1, depth labels (3 seeds; held-out-only seed 0) | −0.08 | −0.11 | +0.03 | −0.16 |
| E10 point-cloud control, expert labels | 5.69 | 5.93 | 4.97 | 4.62 |

**Verdict: partly answered.**
- "Pretraining matters when the target is harder" is supported:
  - +1.20 turns overall (4.4 SE);
  - +0.64 on held-out shapes (2.3 SE), against −0.16 on depth labels.
- Both are one seed. Training-seed spread is up to ~0.3 turns, so the overall effect is likely real and
  the held-out one borderline.
- Most of E5's gain is on training shapes (9.01 against the depth policy's 8.08). On held-out shapes it
  is +0.68 over the depth policy, the best student there.

**The held-out BC anomaly** (expert-label students: val BC 0.11, held-out BC 1.9–2.7, rising with
epochs):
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
- Held-out BC is 280 on average (median 0.72). On obj14 and obj12 its unclamped inputs reach \|z\| = 1e5
  and its action means reach 206 (S2).
- With the dead touch input reset to its training value, held-out BC is 1.36 (val 0.36), below the RGB
  students' 1.9–2.7. The blow-up is the dead input plus the missing clamp, nothing else.
- Closed loop, it is the worst policy: 4.62 held-out.
- E10 against E1/E5 therefore compares a broken normalizer, not the modalities.

**Gaps:**
- Seeds 1–2 of E1 and E5: 4 trainings (~2 h each with 2 in parallel) plus 4 held-out-only evals, about
  $3.
- E10 retrained with the ±5 clamp (or dead inputs masked): 1 training plus 2 evals, about $1.50.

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

**Reading.**
1. **Equal pixel damage is not equal input damage.**
   - A point cloud is a set. Random or clustered pixel loss thins it, and farthest-point sampling over
     the ~800 in-box points rebuilds nearly the same 512-point cloud. Coverage stays ≥ 0.85 until 80%
     dropout.
   - The same mask blacks out image pixels, a large shift in input statistics (PSNR 6–17 dB).
   - So the depth policy's tolerance of holes and dropout is real, but it is a property of the
     representation. It is not a fair stressor of "3D understanding".
   - At the 10% level, the RGB students' action change (0.4–0.7) is already 2–3.5× their BC error.
2. **What breaks a policy is a persistent change to the object, more than per-frame magnitude.**
   - At 95% dropout the depth policy's single-frame action change is 0.56 (fresh mask every frame), and
     it keeps 54% of its turns (4.18).
   - With the object hidden the change is smaller (0.45, the same every frame), yet it keeps only 10%
     (0.76).
   - Actions are relative joint-target increments with a 0.8 moving average. Uncorrelated per-frame
     errors average out; a persistent bias integrates into the fingers' targets.
   - This is S5's effect: per-frame blobs and dropout favour the depth policy.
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
- "Depth tolerates holes far better" is true and is explained by the representation.
- "RGB with a pretrained encoder tolerates occlusion better" is true. It is explained by persistent
  object loss, which breaks the depth policy completely, and by the pretrained students' fallback.
- All one seed. The gaps are 10–20 SE of episode noise and far beyond the training-seed spread.

**Gap.** Per-episode (persistent) blobs and dropout would put both sensors on the footing of real
sensors, whose holes persist. About 2 h of evals for the depth policy, #1, #5 and #6 at 2 levels, about
$1.

## Overfitting check

**Answered.** Held-out BC falls every epoch (0.287 → 0.060). CRR at epoch 10 exceeds epoch 20 by 1.9 SE
(suggestive only).

## Proposed follow-ups (all done 2026-11-30; results below)

| # | What | Answers | Cost |
| --- | --- | --- | --- |
| 1 | Seeds 1–2 of E1, E5 (train + held-out-only evals) | C on held-out shapes (+0.64 at 2.3 SE, 1 seed) | ~4 h, ~$3 |
| 2 | Held-out-only evals of seeds 1–2 of #1, #5, #6 | Exp 1 precision with seeds | ~1.5 h, ~$0.75 |
| 3 | #5 retrained with per-env camera jitter (N(0, 1 cm)), then the 6 shifts | Exp 4 without the S1 confound | ~4.5 h, ~$2.30 |
| 4 | E10 (and #10) retrained with the ±5 clamp | C's modality comparison, S2 | ~3 h, ~$1.50 |
| 5 | `enc-dino` frozen ×2 targets; frozen random ×2 | Exp 3's missing cells | ~6 h, ~$3 |
| 6 | Persistent blobs and dropout for the depth policy, #1, #5, #6 | B on equal footing (S5) | ~2 h, ~$1 |
| 7 | ViT-S `act` | Exp 5's missing cell | ~3 h, ~$1.50 |

Priority for the paper: 1 and 2, then 3, then 6. 4, 5 and 7 complete the grid but are unlikely to
change a conclusion.

## Follow-up results (2026-11-30)

All 7 follow-ups ran on `fa1`/`fa2`/`fb` (05:36–06:57 UTC, until Vast credit ran out) and `fa2`/`fa3`/`fc`
(16:17 UTC 2026-11-30 to 01:05 UTC 2026-12-01). Interrupted trainings resumed from their last epoch
(`last.pth` copied into the new run). Every job (95, counting the 10 that finished before the outage) exited 0 and is in GCS (`20261130-*` and
`20261201-*`). Turns per episode, 500 episodes, SE about 0.20 unless noted.

**Follow-up 1: pretraining helps on expert labels, across 3 seeds.**

| Policy | All shapes s0 / s1 / s2 | Mean | Held-out-only s0 / s1 / s2 | Mean | % of depth (5.95) |
| --- | --- | --- | --- | --- | --- |
| E1 none, `act`, expert labels | 7.30 / 7.10 / 7.14 | 7.18 | 5.99 / 6.02 / 6.19 | 6.07 | 102% |
| E5 `enc-dino-da`, `act`, expert labels | 8.50 / 8.11 / 8.19 | 8.27 | 6.63 / 6.74 / 6.50 | 6.62 | 111% |
| E5 − E1 | +1.20 / +1.01 / +1.05 | **+1.09** (6.7 SE) | +0.64 / +0.72 / +0.31 | **+0.56** (3.4 SE) | |

- On depth labels the same contrast (#5 − #1, held-out, 3 seeds) is −0.17. The interaction C asked
  about is real: pretraining matters when the target is the privileged expert.
- SE of a 3-seed mean difference from episode noise: 0.2 × √(2/3) ≈ 0.16. The seed SDs (all shapes 0.11
  for E1, 0.21 for E5; held-out 0.11 and 0.12) are about one episode SE, so this is not optimistic. Every
  seed's difference is positive.
- The held-out BC anomaly replicates: final-epoch held-out BC 2.53 / 2.53 for E1 s1 / s2, 2.23 / 2.02
  for E5 s1 / s2 (val BC 0.11 for all four; `check_bc` agrees).

**Follow-up 2: Exp 1 holds across seeds.** Held-out shapes:

| Policy | s0 | s1 | s2 | Mean | % of depth (5.95) |
| --- | --- | --- | --- | --- | --- |
| #1 RGB, no encoder, `act` | 6.44 | 6.66 | 6.50 | 6.53 | 110% |
| #5 RGB, `enc-dino-da`, `act` | 6.28 | 6.45 | 6.36 | 6.36 | 107% |
| #6 RGB, `enc-dino-da`, `act-3d` | 6.51 | 6.69 | 6.44 | 6.55 | 110% |

All nine students beat the depth policy on held-out shapes, and the seed spread (0.09–0.13) is below the
episode SE. Pretraining and `act-3d` stay null here: #1, #5 and #6 differ by at most 0.19.

**Follow-up 3: with the depth policy's calibration noise, RGB is as robust to camera shifts.**
`paired-data-jitter-v1`: `paired-data-v1`'s recipe with the policy camera moved by N(0, 1 cm) in x and y
per env (measured offset 1.26 cm mean, 3.93 cm max; 640,000 samples, in GCS). #5's recipe trained on it.
All shapes:

| Policy | Clean | 1 cm | 2 cm | 4 cm | 2° | 5° | 10° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| depth policy (trained with 1 cm per-env calibration noise) | 7.75 | 6.45 | 3.93 | 1.73 | 6.81 | 3.44 | 1.30 |
| #5, exact camera pose | 7.38 | 5.22 | 2.96 | 1.16 | 4.30 | 1.48 | 1.05 |
| #5-jitter, N(0, 1 cm) per env | 7.29 | 7.00 | 5.76 | 2.27 | 6.74 | 3.38 | 1.12 |

- Jitter costs nothing clean: 7.29 all shapes, 6.65 held-out-only (#5: 7.38 / 6.28; 3-seed 7.48 / 6.36).
- It removes RGB's extra fragility: equal to the depth policy at 2°, 5° and 10°, better at 1 cm (+0.55,
  about 2 SE) and 2 cm (+1.83). Everything still collapses by 4 cm and 10°.
- Exp 4's "RGB is more fragile" was S1, the training-noise difference, not the modality. 1 seed.

**Follow-up 4: the clamp fixes E10's BC, not its closed loop.**

| Run | Val BC | Held-out BC | All shapes | Held-out-only |
| --- | --- | --- | --- | --- |
| #10 point-cloud control, depth labels (unclamped / clamped) | – | 0.090 / – | 6.74 / 6.81 | 5.87 / 5.77 |
| E10 point-cloud control, expert labels (unclamped / clamped) | 0.36 / 0.36 | 280 / 1.18 | 5.69 / 5.68 | 4.62 / 4.83 |

- S2 is closed: with `obs_clamp=5`, E10's held-out BC is 1.18, below the RGB students' 2.0–2.5.
- Closed loop is unchanged (+0.21 held-out, about 1 SE). E10 copies the expert worst at this budget:
  val BC 0.36 against 0.11 for the RGB students, and 5.68 against E1's 7.18 and E5's 8.27. On expert
  labels the RGB students beat the point-cloud control on the same data (1 seed for E10).

**Follow-up 5: a frozen random encoder is as good as a frozen pretrained one.** 1 seed (seed 0):

| Frozen encoder | `act`: all / held-out-only | `act-3d`: all / held-out-only |
| --- | --- | --- |
| `enc-dino-da` (#7, #8) | 7.36 / 6.44 | 7.32 / – |
| `enc-dino` | 7.41 / 6.59 | 7.38 / 6.56 |
| random weights | 7.45 / 6.74 | 7.16 / 6.55 |
| fine-tuned `enc-dino-da` (#5, #6; 3-seed means) | 7.48 / 6.36 | 7.47 / 6.55 |

- All eight cells lie within 0.32 turns (all shapes) and 0.38 (held-out), about 1–2 SE.
- Probes (held-out R², position / spin 4θ / object − fingertips): frozen random `act` 0.849 / 0.706 /
  0.932; frozen `enc-dino` `act` 0.852 / 0.700 / 0.933; #7 0.854 / 0.709 / 0.934. The `act-3d` cells
  agree with the summary at cos 0.80–0.81, the `act` cells at −0.03 to −0.02 (summary readout 0.716–0.774).
- Reading: on clean frames with depth labels, the image encoder's pretrained features are not what
  control uses. A frozen random ViT-Tiny plus the trained fusion recovers as much object state as
  anything else. Pretraining earns its keep only under noise (B) and on expert labels (C). Frozen
  random encoders were not tested under noise.

**Follow-up 6: persistent masks do not favour RGB; the depth policy barely notices them.** CRR, seed-0
policies, same masks for both sensors; per-frame (from B) → persistent (one mask per episode, redrawn at
reset; `noise.persistent=true`). CRR SE about 20.

| Policy | Clean | Blobs 10 / 30 / 50% | Dropout 10 / 30 / 50 / 80 / 95% |
| --- | --- | --- | --- |
| depth policy, per frame | 841 | 846 / 834 / 794 | 840 / 855 / 875 / 785 / 456 |
| depth policy, persistent | | 825 / 818 / 775 | 851 / 832 / 842 / 768 / 438 |
| #1 none, `act`, per frame | 819 | 530 / 116 / 58 | 591 / 89 / 34 / 21 / 20 |
| #1, persistent | | 455 / 104 / 57 | 573 / 117 / 41 / 19 / 21 |
| #5 `enc-dino-da`, `act`, per frame | 804 | 653 / 458 / 373 | 710 / 427 / 323 / 306 / 309 |
| #5, persistent | | 596 / 374 / 288 | 682 / 387 / 271 / 225 / 260 |
| #6 `enc-dino-da`, `act-3d`, per frame | 812 | 562 / 259 / 226 | 673 / 380 / 256 / 201 / 200 |
| #6, persistent | | 436 / 176 / 141 | 647 / 287 / 202 / 137 / 146 |

- The depth policy loses at most 4% (33 CRR at 50% dropout, under 2 SE) from making the masks persistent.
  RGB loses more under blobs: #5 9–23% at 10–50%, #6 22–38%, #1 0–14%. S5's worry, that fresh per-frame masks let relative control average
  the depth policy's errors away, is refuted: if anything per-frame masks were kinder to RGB.
- B's ranking holds under persistent masks: the depth policy far ahead, #5 the best RGB policy at every
  level, #6 above #1 except at 10% blobs. `act-3d`'s robustness cost (#6 below #5) replicates on a fresh
  set of masks (same trained policies, so not a new training seed).

**Follow-up 7: ViT-S `act` gives no gain.** `enc-dino-da-vits`, `act`: 7.58 all shapes, 6.41
held-out-only (ViT-Tiny #5: 7.48 / 6.36, 3-seed means; ViT-S `act-3d` #9: 7.32 all). Probes 0.823 / 0.668
/ 0.916 (position / spin 4θ / object − fingertips), the same as #5 (0.823 / 0.676 / 0.918).

**Run names** (all `train_*` followed by `eval_*` and `h_*` of the same name):
`*-train_rgb_{none,dino-da}_act-expert_s{1,2}`, `*-bc_*-expert_*`, `*-train_pc-control-clamp_act{,-expert}_s0`,
`*-train_rgb_{dino,random}-frozen_{act,act-3d}_s0` with `*-probe3_*`, `*-train_rgb_dino-da-vits_act_s0`,
`*-collect_paired-data-jitter-v1`, `*-train_rgb_dino-da-jitter_act_s0` with
`*-eval_cam_rgb_dino-da-jitter_act_s0_{shift1cm,shift2cm,shift4cm,turn2deg,turn5deg,turn10deg}`,
`*-pnoise_{depth-policy-v1,rgb_none_act,rgb_dino-da_act,rgb_dino-da_act-3d}_{blobs0-2,dropout0-4}`.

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
