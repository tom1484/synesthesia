# Current State

Updated: 2026-12-14

## Current Objective

Produce the paper in [[project/Paper Plan]] (approved 2026-11-19) by 2026-11-29, under $50 of rented
GPUs. Two headline questions:

1. Can an RGB-and-touch policy match the depth-and-touch policy?
2. What does each kind of distillation contribute: pretraining the image encoder on vision models
   (DINOv2; DINOv2 + Depth Anything), and copying the depth policy's actions, or actions plus its
   3D summary?

Steps and status: [[experiments/Experiment Plan]]. Names: Paper Plan Appendix A.

## Active Work

**Label-swap experiments and analysis G1–G4: all runs complete (2026-12-04 22:02 UTC)**, results in
[[plans/Label-Swap Experiments]] ("Results") and [[plans/Analysis of Unexpected Results]] ("Results"). All 188
label-swap and analysis runs are in GCS with exit code 0; every training has `best.pth` there.
- Pretraining's held-out gain on expert labels (interaction +0.55 / +0.37 turns for `enc-dino` / `enc-dino-da`)
  is protection from overfitting the training shapes: a frozen random ViT matches every pretrained encoder on
  held-out shapes; only fine-tuning from random initialization falls behind. Pretrained features add nothing
  frozen; fine-tuned they help on training shapes (+0.3–0.6). `enc-dino-da` = `enc-dino`; `act-3d` does not
  help on expert labels.
- On expert labels every full run is past its best on held-out shapes (held-out BC lowest at epochs 1–3);
  G3's 20%-data, quarter-step `enc-dino-da` run reaches 7.80 held-out turns against 6.78 for the full run.
- Vision is worth about 45% of CRR (blind student ~455; upstream's no-point-cloud student 480; RGB ~810;
  depth 853). The depth policy uses its summary; an observation-predicted one keeps 68% / 83%.
- `lx` and `g4` are destroyed (lx 2026-12-04 22:10 UTC at the user's request, after the GCS check); no Vast
  instances remain. The user will discuss the results next.
- Possible follow-up (not approved): full-data training stopped early, or chosen on held-out BC.

**Presentation videos (2026-12-07, user's request):** `videos/demo-clean.mp4` and `videos/demo-occlude.mp4`
(git-ignored; copies in `gs://dml-final-512920-mlinfra/in-hand-rotation/presentation/videos/`). Each is 15 s,
912 x 912, a 2 x 2 grid of the four held-out shapes seen through the DINO+DA student's own camera
(`rgb_dino-da_act_s0`, 224 x 224 scaled 2x, real time), with shape names and a turn counter that starts at 0
with the clip. Frames: `evaluate.video_envs=32` with `task.env.objectAssign=cycle` (8 episodes per shape),
runs `20261207-043842-vid_rgb_dino-da_act_clean` (CRR 809) and `20261207-044123-vid_rgb_dino-da_act_occlude1`
(occlusion 30%, CRR 544; the box hides over 90% of the object in 21 of 32 episodes);
`20261207-043814-vid_rgb_dino-da_act_clean` in GCS is a failed first try (Hydra parse error). Picks
(`python -m dml.report.demo_video grid <frames> <out> --tiles ENV:START...`, START in 0.1 s steps): clean
20:99 13:347 30:174 27:87; occluded 12:348 9:76 14:31 3:15. They are each shape's best stretch, not typical:
the irregular block ended by tilting in all 8 episodes in both runs (occluded episode 3 tilts 2.6 s after its
clip), and with the box the cylinder and irregular-block objects are fully hidden in every long episode.
Instance `vid` (Vast 64511440, RTX 3060, $0.088/hr) destroyed 2026-12-07 at the user's request, after both
runs were confirmed in GCS (exit 0, upload ok); no Vast instances remain. Credit $27.88 after it.

**Final report (2026-12-14):** `report/main.tex` with `report/images/` (untracked so far). Figure 1's stills are
one frame per tile with shape names and no turn counters (`demo_video grid-still`, same runs): clean
20:144 13:407 30:234 27:147; occluded 12:438 9:121 14:76 3:120 (ENV:STEP). The occluding box moves between
episodes, and the cylinder is hidden in every frame of its clip. The review copy `report.orig.tex`,
`report.patch` (diff to `report/main.tex`) and `report.wdiff.txt` sit in the repo root. Not compiled locally (no TeX).

**Midpoint report (2026-12-02):** a paper-style summary of both experiment sets (Paper Plan Exp 1–5;
noise and expert labels A, B, C) for collaborators, with setting, expectation, training results,
metrics, tables and reading per experiment, plus questions for discussion. It is a shared Claude Doc
(https://claude.ai/artifact/8AtGKKof3xh2tG1S4d7j8G), built from [[project/Results Inspection Report]],
which stays the source of every number. Next step: the user and collaborators choose from its
section 6 questions.
Updated 2026-12-04 (as-of chip 2026-12-04): new sections 4.4 (Experiment D, the label swap, with the shorter-training
runs) and 4.5 (Experiment E, how much vision is worth: blind students, upstream's no-point-cloud student, summary
interventions); a "Latest results" block in the Summary; two bullets in section 6's "What the data supports" and an
"Early stopping" question; the new plans in the appendix. Four older claims the new results revise are open
suggestions for the user to accept (Summary pretraining bullet, 4.2 reading, section 6 pretrained-features bullet,
the frozen-random question). Five earlier suggestions by others remain open, untouched.

**Midpoint report v2 (2026-12-05):** the user found the report's labels hard to read (mixed "#1", "E5", "Exp 1",
"A–E", "N1", "S1"). A rewrite with descriptive names is a new Claude Doc, "Seeing Depth Without a Depth Camera:
Midpoint Report v2" (https://claude.ai/artifact/6Xos2fPJxD7NEeHm7cCQYW); the first report is kept unchanged. Same
content and numbers (from the first report at rev 66), no section numbers. Naming system (use it in anything
written for the user from now on; its appendix maps every old label and run-name part):
- Encoders: scratch (was `none`), DINO, DINO+DA, DINO+DA ViT-Small, frozen random / DINO / DINO+DA.
- Targets: actions only (`act`), with summary loss (`act-3d`). Labels: depth-policy labels, expert labels;
  data: depth-driven, expert-driven. Others: jitter-trained, point-cloud student (± input clamp), blind student,
  upstream's no-point-cloud policy, summary replacement, shorter training.
- Experiments: RGB vs depth, Distillation grid, Frozen encoders, Camera shifts, Larger encoder (Exp 1–5);
  Training budget (A), Expert labels (C), Perception noise (B), Label swap (D, G3), Value of vision (E: G1, G2, G4).
- Metrics: turns, reward (was CRR), action error (was BC), spin mod 90° / 180° (was 4θ / 2θ).
Next: the user wants to discuss how to present the results.

**Follow-ups 1–7 of the inspection report: done 2026-12-01 01:05 UTC** (user-approved 2026-11-30: "run
all the follow-ups"). Results are folded into every section of [[project/Results Inspection Report]] (one table of every
policy: "All policies at a glance"). Headlines: pretraining helps on expert labels across 3 seeds (E5 − E1 +1.09 all
shapes, +0.56 held-out); #5 trained with the depth policy's 1 cm per-env camera jitter is as robust to
camera shifts as the depth policy (Exp 4's RGB fragility was S1); a frozen random ViT-Tiny matches frozen
pretrained encoders on clean frames; persistent masks barely change the depth policy and hurt RGB more
(S5 refuted); the clamp fixes E10's held-out BC (1.18) but not its closed loop; ViT-S `act` null.

Code: `6b435f3` (`noise.persistent`, `policy.obs_clamp`, `cameras.jitter_m`). New dataset in GCS:
`paired-data-jitter-v1`. Credit ran out mid-way (06:57 UTC 2026-11-30); after the top-up `fa1` and `fb`
had lost their GPUs, so `fa3` and `fc` replaced them (data via `vastai copy` off the stopped disks, or
GCS). Interrupted trainings resumed with `bash -c "cp /workspace/checkpoints/<OLD RUN>/{last,best}.pth
$MLINFRA_CKPT_DIR/ && python -m dml.stages.train_policy ..."`.

**Instances:** none. All seven (`fa1`, `fa2`, `fa3`, `fb`, `fc`, `x4090`, `work`) were destroyed at the
user's request at 17:33 UTC 2026-12-02, after checking that all 85 follow-up runs (each training with
`best.pth` and `last.pth`) and `paired-data-jitter-v1` are in GCS. The next step rents fresh machines.

**Results inspection done (2026-11-25): [[project/Results Inspection Report]]** (plan:
[[plans/Results Inspection]]). It supersedes readings below where they differ:

- **Exp 1, answered:** on held-out shapes (500 episodes each), every RGB student matches or beats the
  depth policy (6.28–6.63 turns against 5.95; 106–111%). Not explained by the depth side's calibration
  noise (6.10 with the exact pose).
- **Exp 2, answered on clean frames (null):**
  - `act-3d` aligns the fused vector with the depth summary (cos 0.81) but adds no object information.
  - 77% of the summary is linearly predictable from joints and touch alone. The `act` students already
    hold as much object information as summary plus observation.
  - `act-3d` fits the rest only on training shapes (readout 0.95 against 0.72 held-out).
- **Exp 3:** frozen ≈ fine-tuned for `enc-dino-da`. The encoders alone read object position and spin
  nearly as well as joints and touch. Cells missing.
- **Exp 4:** valid measurement. RGB vs depth is confounded by training: the depth policy was trained
  with 1 cm per-env calibration noise, RGB with none.
- **Exp 5:** null.
- **C:**
  - Pretraining helps on expert labels (E5 − E1: +1.20 overall, +0.64 held-out; 1 seed).
  - The students' held-out BC gap is real generalization, not a bug.
  - E10's BC blow-up is one dead touch sensor (16) plus the missing clamp.
- **B:**
  - The noise conditions are correct on both sensors.
  - Equal pixel damage is not equal input damage: point sets survive holes and images don't.
  - Persistent object loss breaks the depth policy: 0.64 turns with over 95% of the object occluded,
    against 3.76 for #5, and 0.76 with the object removed, against 3.25 for #10 on the same clouds.
- **Measurement fixes:**
  - agreement is now a linear readout (cosine needs shared coordinates);
  - spin probes replace rot6 (symmetric shapes);
  - RGB `object_hidden` leaks the silhouette.
- **Proposed follow-ups (not started; need approval):** the report's table, priorities 1–2 first
  (seeds for E1/E5 and held-out seeds for #1/#5/#6).


Steps 1–9 are done (step 9 for the 10-policy starting table): `expert-v2`, `expert-demos-v1`, `depth-policy-v1` (CRR 853, 77% of the expert),
`paired-data-v1` (640 k) and `paired-data-heldout-v1` (20 k), all in GCS. Step 9 starts from a 10-policy
table ([[decisions/0017 Starting policy table, recording noise and a matched-budget depth control]]).

Steps 6 and 7 done: `pretrain-images-v1` (100,096 images; caches `.dinov2-l14`, `.depth-anything-v2-l`);
`enc-dino`, `enc-dino-da`, `enc-dino-da-vits` (30 epochs; best val loss 0.132, 0.080, 0.064) promoted to
`pretrained/` and in GCS.

All 10 starting policies trained (20 epochs, seed 0) and evaluated (500 episodes, all 16 shapes, mean
actions, `task=axis_x_pc`; CRR standard error about 23; training shapes 377 episodes, held-out 123):

| # | Policy | Val BC | CRR | Training shapes | Held-out | Turns |
| --- | --- | --- | --- | --- | --- | --- |
| | depth policy (`depth-policy-v1`) | | 852.8 | | | 7.83 |
| 1 | RGB, no encoder, `act` | 0.0472 | 819.2 | 850.5 | 723.3 | 7.54 |
| 2 | RGB, no encoder, `act-3d` | 0.0528 | 812.4 | 863.3 | 656.6 | 7.48 |
| 3 | RGB, `enc-dino`, `act` | 0.0487 | 802.1 | 828.6 | 721.0 | 7.37 |
| 4 | RGB, `enc-dino`, `act-3d` | 0.0534 | 770.5 | 810.8 | 647.2 | 7.09 |
| 5 | RGB, `enc-dino-da`, `act` | 0.0491 | 804.0 | 819.8 | 755.8 | 7.38 |
| 6 | RGB, `enc-dino-da`, `act-3d` | 0.0538 | 812.0 | 841.5 | 721.3 | 7.48 |
| 7 | RGB, `enc-dino-da` frozen, `act` | 0.0505 | 798.8 | 812.2 | 757.6 | 7.36 |
| 8 | RGB, `enc-dino-da` frozen, `act-3d` | 0.0574 | 793.1 | 825.2 | 694.8 | 7.32 |
| 9 | RGB, `enc-dino-da-vits`, `act-3d` | 0.0574 | 797.6 | 818.8 | 732.5 | 7.32 |
| 10 | point-cloud control, `act` | 0.0955 | 733.2 | 776.0 | 602.0 | 6.74 |

Runs: `queues/policies-a`, `policies-b2`, `policies-c` on `x4090` (`*-train_rgb_<cell>_s0`,
`*-eval_rgb_<cell>_s0`), all in GCS. Overfitting check (rerun of #4 with
`policy.heldout_dataset=paired-data-heldout-v1`, `save_epochs=[5,10,15]`; `*-train_rgb_dino_act-3d-ho_s0`):
held-out-shape BC falls every epoch (0.287 -> 0.0601; val 0.0530), so BC does not overfit. Closed-loop CRR
by checkpoint (overall / training shapes / held-out shapes): ep5 814.6 / 841.3 / 732.8; ep10 843.6 / 885.2 /
716.0; ep15 786.8 / 820.2 / 684.5; ep20 784.6 / 818.5 / 680.8 (SE ~22 overall, ~45 held-out). Epoch 20
reproduces #4 (770.5 / 647.2) within noise; the ep10 -> ep20 drop (59, ~1.9 SE) is suggestive, not
established. Lower BC past epoch 10 does not buy CRR.

`act-3d` weight: 0.3 ([[decisions/0018 act-3d summary weight 0.3]]; the sweep's four weights are within
noise of each other). The control's pipeline is verified: the depth policy's own weights in
`PointCloudPolicy` reproduce its 3D summary exactly and reach val BC 0.0056 (with upstream's ±5 clamp on
the normalized observation; 0.50 without it, which only matters for the depth policy's own statistics).

On `x4090` (from 01:50 UTC 2026-11-23): queues `cam-a`, `cam-b` ran Experiment 4's camera shifts (#1–#6
and the depth policy; shift 1, 2, 4 cm; turn 2, 5, 10 degrees; 42 evals named `eval_cam_<policy>_<shift>`).
13 of them hit CUDA OOM when the overfit evals ran as a third simulator (keep at most 2 simulators plus 1
training, or 1 simulator plus 2 trainings); they rerun in queue `cam-redo` (06:06 UTC). Queue `seeds` trains and
evaluates seeds 1 and 2 of #1–#6 (`*-train_rgb_<cell>_s<seed>`, ~14 h); queue `overfit` then trains
`train_rgb_dino_act-ho_s0`. tmux `final-stop` (`/workspace/final_stop2.sh`) waits for `overfit`, `seeds`, `cam-redo`, then
stops the instance. Run and queue names may not contain '.' (`0d6915f`).

Seeds 0–2 of #1–#6 (queue `seeds` done 21:19 UTC 2026-11-23; evaluation seed 0, 500 episodes each;
mean ± standard error over the 3 seeds; training / held-out shapes are 3-seed means):

| # | Policy | Seed 0 / 1 / 2 | Mean | Training shapes | Held-out shapes |
| --- | --- | --- | --- | --- | --- |
| 1 | no encoder, `act` | 819 / 792 / 850 | 820.3 ± 16.7 | 853.7 | 717.7 |
| 2 | no encoder, `act-3d` | 812 / 804 / 788 | 801.6 ± 7.2 | 835.2 | 698.6 |
| 3 | `enc-dino`, `act` | 802 / 818 / 786 | 802.1 ± 9.3 | 828.0 | 722.7 |
| 4 | `enc-dino`, `act-3d` | 771 / 790 / 834 | 798.2 ± 18.9 | 837.5 | 677.6 |
| 5 | `enc-dino-da`, `act` | 804 / 828 / 810 | 813.9 ± 7.1 | 843.9 | 722.2 |
| 6 | `enc-dino-da`, `act-3d` | 812 / 810 / 815 | 812.2 ± 1.6 | 836.0 | 739.4 |

All six lie within 22 of each other, inside about 1.5 standard errors: with the depth policy as the
target, neither pretrained encoders nor `act-3d` change CRR. One cell's seeds spread up to 63 (#4), so
single-seed gaps of that size are noise. Copying the depth policy is easy at this budget (the depth policy
copying the expert reaches only ~410–425 at the same 12 M samples;
[[plans/Noise and Expert-Label Experiments]]), which motivates the expert-label runs.

Experiment 4 (camera shifts) results, CRR (change from unshifted), 500 episodes each, SE ~20:

| Policy | Unshifted | 1 cm | 2 cm | 4 cm | 2° | 5° | 10° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| depth policy | 852.8 | 697 (−156) | 420 (−433) | 174 (−679) | 737 (−115) | 363 (−490) | 123 (−730) |
| #1 none, `act` | 819.2 | 596 (−223) | 237 (−582) | 106 (−714) | 442 (−377) | 133 (−686) | 55 (−764) |
| #2 none, `act-3d` | 812.4 | 543 (−270) | 215 (−597) | 60 (−753) | 413 (−400) | 92 (−720) | 38 (−774) |
| #3 `enc-dino`, `act` | 802.1 | 533 (−269) | 222 (−580) | 72 (−731) | 382 (−420) | 122 (−680) | 44 (−758) |
| #4 `enc-dino`, `act-3d` | 770.5 | 499 (−272) | 239 (−531) | 83 (−688) | 373 (−397) | 132 (−638) | 77 (−694) |
| #5 `enc-dino-da`, `act` | 804.0 | 565 (−239) | 319 (−485) | 124 (−680) | 467 (−337) | 159 (−645) | 115 (−689) |
| #6 `enc-dino-da`, `act-3d` | 812.0 | 548 (−264) | 237 (−575) | 107 (−705) | 446 (−366) | 170 (−642) | 69 (−743) |

Every policy, the depth teacher included, collapses by 4 cm or 5°. The RGB students lose more than the
teacher at small shifts (1 cm, 2°). Neither pretrained encoders nor `act-3d` buy robustness; `enc-dino-da` +
`act` is mildly best among the students at 2 cm and 2°. Single seed; #7–#9 and the control were not run.
(`/workspace/camtable.py` builds this table.)

Perception noise and expert labels ([[plans/Noise and Expert-Label Experiments]]; done 2026-11-24, all
runs in GCS). Seed 0, 500 episodes, mean actions, CRR SE about 20 (held-out shapes about 45).
Conditions: shared masks in the depth camera's view, applied to both sensors: **blobs** (clustered
holes, 10/30/50% of the view), **occlusion** (one rectangle per episode, 10/30/50%), **dropout**
(independent pixels, 10/30/50/80/95%); each sensor's **own noise** at 3 levels (depth: 5/10/20 mm at
0.5 m growing with z², edge dropout, quantization; RGB: brightness/colour jitter, blur, pixel noise).
Depth-side runs are `*-noisefix_*` (the first `*-noise_depth*`/`*-noise_pc*` runs had a bug, below).

CRR (clean = no noise):

| Policy | Clean | Blobs 10/30/50 | Occlusion 10/30/50 | Own noise 1/2/3 | Dropout 10/30/50/80/95 |
| --- | --- | --- | --- | --- | --- |
| depth policy | 841 | 846 / 834 / 794 | 693 / 223 / 50 | 854 / 828 / 661 | 840 / 855 / 875 / 785 / 456 |
| #1 none, `act` | 819 | 530 / 116 / 58 | 681 / 266 / 126 | 822 / 739 / 485 | 591 / 89 / 34 / 21 / 20 |
| #2 none, `act-3d` | 812 | 395 / 23 / 11 | 610 / 236 / 39 | 822 / 785 / 503 | 583 / 63 / 20 / −16 / −22 |
| #3 `enc-dino`, `act` | 802 | 679 / 441 / 307 | 702 / 455 / 288 | 791 / 727 / 406 | 713 / 348 / 173 / 68 / 77 |
| #4 `enc-dino`, `act-3d` | 771 | 481 / 146 / 116 | 681 / 385 / 208 | 810 / 724 / 443 | 672 / 281 / 175 / 78 / 67 |
| #5 `enc-dino-da`, `act` | 804 | 653 / 458 / 373 | 716 / 515 / 349 | 802 / 759 / 552 | 710 / 427 / 323 / 306 / 309 |
| #6 `enc-dino-da`, `act-3d` | 812 | 562 / 259 / 226 | 689 / 296 / 186 | 804 / 743 / 487 | 673 / 380 / 256 / 201 / 200 |
| E1 none, `act`, expert labels | 789 | 725 / 343 / 99 | 638 / 209 / 45 | 801 / 778 / 517 | 668 / 302 / 123 / 15 / 11 |
| E5 `enc-dino-da`, `act`, expert labels | 922 | 788 / 411 / 211 | 753 / 232 / 71 | 916 / 812 / 523 | 738 / 376 / 198 / 83 / 63 |
| E10 point-cloud control, expert labels | 612 | 605 / 589 / 617 | 548 / 321 / 153 | 644 / 615 / 577 | 632 / 634 / 608 / 618 / 540 |

- **RGB is not more tolerant than depth overall; it depends on the corruption.** Holes and dropout
  barely touch the point-cloud policies (farthest-point sampling over ~1,075 in-box pixels refills
  the cloud; at 50% blobs the depth policy keeps 94% of its clean CRR, the best RGB policy 46%).
  Large occlusions are the exception: at 30% and 50% the depth policy falls to 223 and 50 while #5 keeps
  515 and 349 (and #3 455/288), gaps of 6–15 SE. Without a pretrained encoder (#1) RGB is as fragile as
  depth under occlusion and far worse under holes.
- **Pretrained encoders matter under noise, though not on clean frames.** Ranking `enc-dino-da` >
  `enc-dino` > none holds under blobs, occlusion and dropout (blobs 30%: 458 / 441 / 116). `act-3d` costs
  robustness in every encoder (blobs 30%: 259 vs 458 with `enc-dino-da`). One seed, but the gaps are
  10–20 SE.
- **Bug fixed during this run (`c1d16fa`):** a lost depth pixel read 0, which puts its point at the
  camera; the camera (about 0.74, 0.25, 0.41 m from the arm root) lies inside upstream's crop box
  (x 0.5–10, y ±1, z 0.12–0.8), so farthest-point sampling always kept that outlier and every depth-side
  condition collapsed to CRR ≈ −15. Lost pixels now read NaN (cropped); short clouds are padded by
  repeating sampled points instead of zeros at the arm root. Clean CRR with the change: 842.7 (841.0
  before). The earlier "unique points" counts in the plan included the outlier and zero padding.

Expert labels (C): RGB students and the control trained on `expert-v2`'s mean actions
(`paired-expert-v1`, 640 k, expert driving; `paired-expert-heldout-v1`, 20 k; both in GCS), 20 epochs,
seed 0. CRR overall / training shapes / held-out shapes:

| Policy | Best (val BC) | Epoch 10 | Same cell on depth-policy labels |
| --- | --- | --- | --- |
| E1 none, `act` | 789 / 819 / 700 | 834 / 861 / 749 | #1: 820 (3 seeds) |
| E5 `enc-dino-da`, `act` | **922** / 980 / 745 | **930** / 980 / 776 | #5: 814 (3 seeds) |
| E10 point-cloud control | 612 / 637 / 536 | 584 / 613 / 498 | #10: 733 |

- **Pretraining matters when the target is harder:** E5 − E1 = +133 (best) / +96 (epoch 10), against
  −6 on depth-policy labels (3-seed means). The gap is 3.3–4.5 SE of a difference (one seed). E5 beats the
  depth policy itself (841), mostly on training shapes (980 vs 881; held-out 745 vs 734).
- Held-out BC on expert labels rises from epoch 1 (E1 1.43 → 2.65; E5 1.29 → 1.95; val 0.11) while
  closed-loop CRR does not fall much (E1 834 at epoch 10 vs 789; E5 flat). E10's held-out BC is huge
  (6,102 → 284): its normalized inputs extrapolate on unseen shapes; its CRR is the lowest.
- Expert labels do not make students more robust: E5 under occlusion 30% gets 232 against #5's 515.

Every dataset and pretrained model is in GCS (`/workspace/push_all.sh`, 09:14 UTC). `x4090` was stopped overnight and restarted with its GPU.

Then: encoder probes; evaluations (step 10).

## Implementation Status

- **Tests:** CPU suites green (`tests/` under Python 3.8 and 3.11). The GPU tools' tests are in ml-infra.
  `tests/test_imagined_pc.py`'s Open3D comparisons skip on this Mac (Open3D won't load next to torch) and
  pass on instances (`pip install pytest` first; the image has none).
- **Run on a GPU and checked:**
  - policy camera at the depth camera's pose, created in upstream's camera loop (`task.env.policyRgb`);
  - fixed colors (needed the upstream `color: False` fix);
  - `dml.stages.camera_cost` in both modes ([[decisions/0010 RGB camera at the depth camera's pose]]);
  - `vectorImaginedPc` (`dml.sim.check_imagined_pc`) and `evaluate` with `driver=expert_v2`.
- **Written and tested on CPU only, never run on a GPU:**
  - `collect` kinds `images` (half the envs at the policy pose, `cameras=pretrain_mixed`) and `paired`
    (`dml.sim.record.record_paired`, `dml.sim.depth_policy.DepthPolicy`);
  - `evaluate` driver kinds `depth` and `rgb`, and camera shifts;
  - `objectSubset`/`objectAssign` task patch (and `collect.objects=train|heldout`);
  - `dml/wrappers/collect_expert_demos.sh` (256 envs, one iteration of 200 × FILES steps, because
    upstream names files by step index) and `dml/wrappers/train_depth_policy.sh`;
  - Depth Anything V2 teacher ([[decisions/0014 Depth Anything features pooled to the patch grid]]);
  - `train_policy` and `RGBPolicy` ([[decisions/0013 RGB policy layers and the 3D-summary loss]]);
  - `probe` (kinds `policy`, `depth`, `encoder`).
- **Configs:** `driver/expert_v1|expert_v2|rgb|depth_policy_v1`, `depth/depth_policy_v1`,
  `task/axis_x_pc`, `cameras/policy|pretrain_mixed`, `teachers/dinov2|dinov2_da`; `policy:`, `probe:`,
  `camera_cost:`, `colors:` in `config.yaml`. `expert_v2.yaml` reads `pretrained/expert-v2`;
  `depth_policy_v1` points at a model that doesn't exist yet. The old `exp/R1|D2p|V5.yaml`
  are not renamed.
- **Not written:** the report (tables and figures from `metrics.json`); experiment configs under the
  new names (`exp/`).
- **Upstream patches** (`# dml:`) are listed in [[architecture/modules/Upstream Task and Distillation]]:
  - contact slots padded to 49; the reset patch; `initRotX`/`initRotXRandom`; `hideObjectRot`;
  - `objectSubset`/`objectAssign`; `policyRgb` camera; honoring `color: False`.
- **Infra:** working ([[architecture/modules/Infra Contract]], `infra/GUIDE.md`).
  - Since 2026-12-06 (user's request) the tools are ml-infra (`tom1484/ml-infra`, private), pinned as
    the submodule `infra/ml-infra` and configured by `mlinfra.yaml`
    ([[decisions/0019 GPU tools come from ml-infra]]); the in-repo copy (`infra/bin`, `cli`, `remote`,
    `tests`) is gone. Clone with `--recurse-submodules`; collaborators need access to both repos. Launches bill the
    Vast team `synesthesia` through `~/.config/mlinfra/vast-synesthesia.key`. Checked without renting:
    `gpu doctor`, ml-infra's end-to-end checks on this project's image, and a cached image build. Not yet
    on a rented GPU: on the first launch, read `gpu-check`'s Isaac Gym and project sections.
  - Always use `queue --stop-instance` for unattended runs.
  - `gpu launch` is now safe to run concurrently.
  - Data traps:
    - GCS downloads to Vast cost about $0.12/GB, so record and train on the same machine;
    - upstream `.pt` demonstrations are about 20 KB per transition (float32 808-point cloud).

## Instances and budget

- **`g4`** (Vast, $0.473/hr) ran G4 from 2026-12-04 00:15 to 04:54 UTC; destroyed 04:58 UTC at the user's
  request after all six of its runs (`pull_expert-demos-v1`, `train_depth-policy-nopc_s0`,
  `eval_depth_nopc_it{1000,3000,5000}`, `h_depth_nopc_it5000`) were confirmed in GCS with exit 0.
- **Credit:** $50.45 at 2026-12-03 21:21 EST after the user added $20; about $28 more is needed to finish
  everything on `lx` and `g4`. $46.56 at 23:54 EST with only `lx` left ($1.07/hr).
- **`lx`** (destroyed 2026-12-04 22:10 UTC; Vast 63936908; 2× RTX 4090, EPYC 9654P, 377 GB RAM, 360 GB disk; $1.073/hr), launched 2026-12-03
  for the label-swap experiments. Isaac Gym jobs run on GPU 0 only; trainings are pinned with
  `CUDA_VISIBLE_DEVICES`. Every earlier machine has been destroyed (the last seven on 2026-12-02 at the user's
  request); all data, checkpoints and run outputs are in `gs://dml-final-512920-mlinfra/in-hand-rotation/`
  (`datasets/`, `pretrained/`, `experiments/`). A new machine pulls what it needs with `data pull NAME
  [--pretrained]` and `ckpt pull RUN` (GCS downloads to Vast cost about $0.12/GB).
- **Lesson (three times now):** a stopped Vast instance often cannot be restarted (its GPU is rented by
  someone else: "Required resources are currently unavailable, state change queued"; cancel the queued
  start with `vastai stop instance`). Keep a machine running from one step straight into the next, push
  anything needed to GCS, and use `--stop-instance` only where the next step will run elsewhere anyway.
- **Renting:** `gpu launch` refuses offers above `--max-price` ($0.60/hr by default) and the offer price
  includes disk (`storage_cost * disk / 730`), so rank offers by total price at 260 GB.
- **Personal-account instances** `eval`, `r1b`, `trace` show as `gone?` (the CLI key acts on the Vast
  team). The owner should check the personal account in the console.

## Open Questions

In blocking order ([[project/Open Questions]]):

1. Whether upstream BC gives a good enough depth policy.
2. Sizes of `expert-demos` and `paired-data`: speed is solved; disk (about 20 KB per transition) is now
   the limit.
3. The 3D-summary loss weight.

## Next Actions

1. Paper: Table 1 from the held-out-only evaluations (`h_*`, 3 seeds for #1/#5/#6 and E1/E5); Figure 3
   from the probes and summary readouts (`probe3_*`, `probe4_*`); the noise reading from N1/N2 and the
   persistent-mask runs (`pnoise_*`). All numbers are in [[project/Results Inspection Report]].
2. Remaining open items are listed under "Still open" in that report; each needs freshly rented machines.

