# Results Inspection

Status: **done 2026-11-25.** Approved by the user 2026-11-24 ("Approved, run both phases and ping me when
done"). Results, verdicts and proposed follow-ups: [[project/Results Inspection Report]]. Added during
the run: summary readout (agreement without shared coordinates), probes with the observation appended,
the dead-input and per-step BC checks, and the depth policy with exact calibration (S1).

Goal: for every question in [[project/Paper Plan]] and every side experiment, check the purpose and the
settings again, then decide from the runs done so far whether it is **answered**, **partly answered**
or **not answered**. Where a result differs from what we expected, look for the cause. Check that each
evaluation setting does what we say it does. The perception-noise conditions get the closest look,
because the 28 depth-side runs were already wrong once.

## Standard of evidence

- **Metric.** [[decisions/0011 Success and the main metric]] makes **turns per episode on the held-out
  shapes** the main metric. Most of our reports used **CRR on all 16 shapes**. Every verdict is checked
  on both. Survival time, success rate and how episodes end are also reported, as the decision asks.
- **Precision.** Evaluations ran 500 episodes over all 16 shapes, so the held-out shapes got only 123
  episodes (CRR SE about 45, against about 20 overall). The Paper Plan asked for 500 episodes on the
  held-out shapes.
- **Seeds.**
  - Experiment 2: 3 seeds, so the SE comes from the spread between seeds.
  - Everything else: 1 seed, so the SE covers only episode noise. Training-seed spread reached 63 for
    #4, so single-seed gaps under about 65 are not counted.
- **Verdicts:**
  - **Answered:** the effect, or a confident null, is clear at that precision on the main metric, and
    the settings check passes.
  - **Partly answered:** something is missing (seeds, cells, held-out precision, the mechanism analysis)
    or a settings caveat remains.
  - **Not answered:** no runs, or invalid runs.

## Current reading (not yet verified; the inspection confirms or corrects each line)

| Question | Runs so far | Current reading | Main gaps |
| --- | --- | --- | --- |
| Exp 1: can RGB match depth? | depth policy, #1–#9, E1/E5, expert | RGB reaches about 96–98% of the depth policy's overall CRR. Held-out is about equal, within SE 45. E5 (expert labels) beats the depth policy. | Partly: the main metric and held-out precision are missing; clean conditions differ between the two sensors (see S1) |
| Exp 2: what does each kind of distillation add? | #1–#6 × 3 seeds | No effect on clean frames from pretraining or `act-3d` (expected both to help). Under noise, pretraining helps a lot and `act-3d` hurts. | Partly: the representation analysis (agreement, 3D probe; Figure 3) was never run, so the mechanism is untested |
| Exp 2 interaction | same | Nothing to interact: both main effects are null | Not answerable on depth labels; maybe answerable on expert labels |
| Exp 3: frozen or fine-tuned? | #7, #8 (`enc-dino-da` frozen), 1 seed | Frozen ≈ fine-tuned | Partly: `enc-dino` frozen and the frozen random encoder were never run; 1 seed |
| Exp 4: camera shifts | #1–#6 and the depth policy, 6 shifts | Everything collapses by 4 cm or 5°. RGB is more fragile at small shifts. Encoders don't help. | Partly: a training asymmetry (S1) may explain the fragility; frozen encoders and #10 were not shifted |
| Exp 5: larger encoder | #9 (ViT-S, `act-3d`), 1 seed | No gain | Partly: `act` cell missing; the plan's reading ("capacity or missing information") assumes a gap that does not exist on depth labels |
| A: depth policy at the students' budget | 4 checkpoints | ~410–425 at 10–20 M samples | Answered as a measurement; its use as "the expert is harder to copy" is confounded by recipe (see S4) |
| C: expert labels | E1, E5, E10, 1 seed | E5 − E1 = +133, against −6 on depth labels | Partly: 1 seed; held-out BC anomaly; E10 failure; held-out precision |
| B: perception noise | 7 policies + E × 14 conditions | Depth tolerates holes and dropout far better. RGB with a pretrained encoder tolerates big occlusions better. | Partly: whether each condition really changes each sensor's input by a comparable amount is unmeasured (N1) |
| Overfitting check | #4 rerun, 4 checkpoints | No BC overfitting; CRR ep10 > ep20 by 1.9 SE | Answered (suggestive part stays suggestive) |

## Settings suspicions to verify (found while writing this plan)

- **S1. Clean conditions differ between the sensors.**
  - Upstream perturbs the depth side on every frame: 0.6% multiplicative point noise, and a per-env
    camera calibration error of about 1 cm used when turning depth into points (`vec_task.py`, camera
    loop).
  - The depth policy was trained with both.
  - The RGB camera sits at the exact pose with fixed colors, so the RGB students never saw any pose
    error.
  - This could explain why RGB is more fragile at a 1 cm shift (Exp 4). It may also flatter RGB in
    clean evaluations.
- **S2. The point-cloud control may be missing upstream's observation clamp.**
  - `dml/policies/pointcloud.py` floors the std but shows no ±5 clamp.
  - The pipeline check found val BC 0.0056 with the clamp and 0.50 without.
  - Suspected cause of E10's held-out BC (6,102 → 284) and maybe of #10's low CRR (733). That would
    make "RGB beats the point-cloud control at matched budget" a recipe effect, not a modality effect.
- **S3. Padding on clean frames.**
  - The fix `c1d16fa` changed `process_robot_pc` for every frame, not just noisy ones. It pads clouds
    with fewer than 512 in-box points by repetition instead of zeros.
  - If clean frames sometimes had fewer than 512 points, the depth policy was trained with zero padding,
    and its clean inputs have changed. The clean check (842.7 vs 841.0) suggests no harm, but how often
    this happens is unmeasured.
- **S4. Step A is confounded by recipe.** It compares upstream's BC recipe (depth policy) with ours (RGB
  students). E1 copies the expert with our recipe at the same 12 M samples and reaches 789, while the
  depth policy reaches ~420 at that budget. "Copying the expert is hard" may partly be "upstream's
  recipe is slow".
- **S5. The masks are not identical across the sensors.**
  - Blobs and rectangles come from the same distribution but separate random draws for each hook.
  - Blobs are fresh every frame (10 Hz), so the depth policy never loses the same surface twice in a
    row.
  - Neither choice is wrong, but both shape how tolerant each sensor looks.

## Phase 1: no GPU (my time only, $0)

1. **Master table from every `metrics.json` in GCS.**
   - Rows: expert, depth policy, #1–#10 (all seeds), E1/E5/E10 (best and epoch 10), and every
     camera-shift and noise run.
   - Columns: turns, CRR, survival time, success rate, end reasons; overall, training shapes and
     held-out shapes; SE throughout.
   - Redo every comparison on turns on held-out shapes, and flag any whose conclusion changes.
2. **Settings audit from each run's recorded command, config and source snapshot** (`run.json`,
   `config.yaml`, `source.tar.gz`):
   - Evaluation protocol identical across the runs being compared: episodes, seed, objects, mean
     actions, camera config, code version.
   - Noise runs: level values match the plan, and the log line "perception noise" is present. The
     `noisefix` runs contain `c1d16fa`, and the RGB noise runs ran the RGB hook.
   - Camera shifts: the depth camera is bumped while its calibrated pose is kept. RGB moves with the
     same random directions (same `shift_seed`).
   - Training: each cell used the intended encoder, target, summary weight, epochs and data split.
     The logs show the pretrained weights loaded (missing or unexpected keys).
   - S1, S2 and S5 from the code paths.
3. **Training curves** for every policy: val BC, held-out BC where tracked, summary cosine by epoch.
   This is a first look at "agreement": does `act-3d` actually pull the fused vector toward the 3D
   summary, and how close do `act` policies get without being asked?
4. **Statistics.** For each claim: the difference, its SE (between seeds where we have 3), and whether
   it holds on held-out shapes.
5. **Fix the notes.** The "unique points" counts in [[plans/Noise and Expert-Label Experiments]] came
   from the buggy pipeline (they included the camera point and zero padding).

## Phase 2: GPU on `x4090` (about 4–5 h, about $2.50; credit $17.58)

`x4090` is stopped with its datasets on disk. Restarting has failed on other machines before. If it
fails, a new machine pulls only the held-out datasets and checkpoints, about 10 GB, about $1.20.

1. **N1: do the noise conditions really change each sensor's input? (your example)**
   - Setup:
     - The depth policy drives clean episodes on all 16 shapes.
     - At fixed moments, each condition is applied to a copy of the same rendered frame, using one mask
       shared by both sensors.
     - Every policy then sees both the clean and the noisy version.
   - Measured for each kind and level:
     - **Depth pixels:** share of in-box pixels lost, and share of object pixels lost (from the
       segmentation image).
     - **Point cloud:** camera points before sampling; unique points after; how often padding happens;
       Chamfer distance to the clean cloud; coverage (share of clean object points with a noisy point
       within 5 mm).
     - **Depth policy:** cosine between its noisy and clean 3D summaries; change in its action.
     - **RGB:** share of object pixels lost; fused-vector cosine and action change for #1, #3, #5, #6,
       E1 and E5.
     - **Own-sensor noise:** depth error in mm at the object; RGB noise in PSNR.
     - **Pictures:** the noisy point cloud from 3 angles and the RGB frame, for 2 envs per condition.
   - Result: closed-loop CRR plotted against the measured input change for each sensor. This shows
     whether "same mask" means "same damage", and whether depth's tolerance of holes is real or just a
     matter of how few pixels reach it.
   - Also measures S3: how often clean frames have fewer than 512 in-box points.
2. **N2: why occlusion breaks the depth policy.**
   - Rerun occlusion 30% for the depth policy, #1, #5 and E5, logging each episode's rectangle and its
     overlap with the object.
   - Compare outcomes against overlap: does depth fail exactly when the object's points vanish, while
     RGB carries on using touch and joints?
   - 4 evals.
3. **H: held-out-only evaluations**, the Paper Plan's main measurement: 500 episodes on the 4 held-out
   shapes.
   - Policies: the expert, the depth policy, #1, #5, #6, #7, #10, E1, E5, E10 (10 evals).
   - This lifts the precision of Experiment 1 and C from SE 45 to about 20.
4. **R: representation analysis** (Paper Plan §3.3, never run). The `probe` stage exists but has never
   run on a GPU, so it gets a smoke test first.
   - Agreement: cosine between each RGB policy's fused vector and the depth policy's 3D summary on
     `paired-data-heldout-v1`.
   - Linear probes from the fused vector to object position, object orientation, and position relative
     to the fingertips.
   - Policies: #1–#6 (seed 0), #7/#8, E1/E5, and the depth policy's own summary as the reference.
   - The three encoders alone (step 7's encoder check, also never run).
5. **E: the expert-label anomaly.**
   - Held-out BC for E1, E5 and E10 broken down by action dimension (6 arm, 16 hand) and by shape.
   - Hypothesis: the expert's arm actions are untrained noise (sigma about 1.0), and they dominate the
     loss on unseen shapes.
   - For E10: the size of its normalized inputs on held-out shapes, with and without the ±5 clamp (S2).

## Phase 3: report

- For each experiment: purpose, the settings check, evidence (tables), verdict, the causes found where
  results missed expectations, and what would close each gap, with costs.
- Saved in `knowledge/project/` and committed; summarized to you in the terminal.
- Follow-up trainings are only **proposed**, never started, for example:
  - 2 more seeds of E1/E5;
  - the point-cloud control retrained with the clamp;
  - the missing Exp 3 cells;
  - RGB with pose augmentation for Exp 4;
  - per-episode (persistent) blobs.

## Cost and time

| Phase | GPU | Cost |
| --- | --- | --- |
| 1. Tables, settings audit, curves | none | $0 (a small GCS download of logs and metrics) |
| 2. N1 probe, N2 occlusion reruns, H held-out evals, R probes, E breakdown | about 4–5 h | about $2.50 |
| 3. Report | none | $0 |

Instance discipline as before: queues with `--stop-instance`, at most 2 simulators + 1 training or
1 simulator + 2 trainings, and everything pushed to GCS before stopping.
