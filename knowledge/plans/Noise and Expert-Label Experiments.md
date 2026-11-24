# Noise and Expert-Label Experiments

Status: **approved by the user 2026-11-23** ("go with the recommendations"; credit will be added as needed).
**Running** from 16:50 UTC 2026-11-23 (code `fbbb462`); see Progress at the end.
Runs on `x4090` (RTX 4090, $0.51/hr) alongside the seed runs. Costs are GPU-hours at that rate; the GPU
is the bottleneck, so running jobs side by side saves wall time, not money.

Two questions:
- **A/C: does pretraining matter when the target is harder?** The RGB students copy the depth policy, a
  target computed from the same view (nearly realizable). The depth policy itself copied `expert-v2`,
  which sees privileged state. Train RGB students on `expert-v2`'s actions instead.
- **B: tolerance to perception noise**, RGB students against the depth policy, under corruptions that
  are comparable across the two sensors.

## A. Depth policy at the RGB students' budget (cheap baseline, first)

The students see 608,782 × 20 = 12.2 M samples; the depth policy saw 204,800 per BC iteration, so the
students' budget is about iteration 60. Evaluate `model_bc_50.pth` (10.2 M), `model_bc_100.pth` (20.5 M)
and `model_bc_250.pth` (51 M) of run `20261121-065727-train_depth-policy-v1_s0` with the usual protocol
(500 episodes, mean actions, seed 0); 500 and up are already measured (CRR 609 at 500).
Caveat: the depth policy's budget came from 5.12 M distinct transitions, the students' from 640 k.

**Cost:** 3 evals, about 0.5 h, **$0.25**.

## C. RGB students trained on the expert's actions

1. **Code:** `collect.labels: depth | expert` for `collect.kind=paired`. With `expert`, `expert-v2`
   drives with its own sampled actions (as `expert-demos-v1` was recorded) and the label is its mean
   action; the depth policy still records its 3D summary, and the point cloud is stored
   (`store_pointcloud=true`) so the point-cloud control can train on the same samples. Test on CPU,
   smoke on the GPU.
2. **Record** `paired-expert-v1` (training shapes, same size and settings as `paired-data-v1`, 640 k)
   and `paired-expert-heldout-v1` (held-out shapes, 20 k, for held-out BC tracking). About 3.5 h.
   Disk: about 107 GB; the instance has 119 GB free, so first delete local copies already in GCS (sizes
   checked): `pretrain-images-v1.dinov2-l14` (53 GB; only encoder training used it), `paired-noise-test`,
   `paired-timing`.
3. **Train** (20 epochs, seed 0, held-out tracking, `save_epochs=[10]`):
   - E1: no encoder, `act` (as #1);
   - E5: `enc-dino-da`, `act` (as #5);
   - E10: point-cloud control, `act` (as #10).
   About 3.5 h.
4. **Evaluate** the three (and epoch 10 of each), about 1.2 h.

**Reading:** E5 − E1 against #5 − #1 (−15 on depth labels) tests "pretraining matters when the target
is harder"; E10 against E1/E5 compares the modalities on the same expert data. One seed: a gap needs to
exceed about 65 (2 SE of a difference) to count.

**Cost:** about 8.2 h, **$4.20**.

## B. Perception noise

Only the depth camera's points are perception; the 168 robot points (from joint angles) and 128 touch
points stay clean, as the RGB policy's proprioception does. The two cameras share a pose
([[decisions/0010 RGB camera at the depth camera's pose]]), so their pixels correspond.

1. **Shared masks (main comparison):** the same corruption, defined in normalized image coordinates
   and applied to both images. A dropped depth pixel becomes background (its point is cropped away);
   a dropped RGB pixel becomes black.
   - pixel dropout: 10, 30, 50% of pixels;
   - occluding rectangles: 10, 30, 50% of the image area.
2. **Each sensor's own noise (secondary, two panels, not head-to-head):** 3 levels each.
   - depth: distance-dependent Gaussian error (σ = k·z², RealSense-like), plus edge dropout and
     quantization;
   - RGB: Gaussian pixel noise with brightness and colour jitter, plus blur.
3. **Code:** a `noise` config group read by `evaluate`; the depth hook in upstream's
   `fetch_camera_observations` (`# dml:`), the RGB hook in our camera rig. Test on CPU, check a few
   rendered frames on the GPU.
4. **Evaluate:** the depth policy and #1–#6, 9 conditions each: 63 evals, about 6 h. Then E1, E5 and
   E10: 27 evals, about 2.6 h.

**Cost:** about 9 h, **$4.50**.

## Totals

| Item | GPU time | Cost |
| --- | --- | --- |
| A. Depth checkpoints at matched budget | 0.5 h | $0.25 |
| C. Expert-label record, train, evaluate | 8.2 h | $4.20 |
| B. Noise evaluations (63 + 27) | 8.6 h | $4.40 |
| Smoke tests and slack | 1 h | $0.50 |
| **New work** | **about 18 h** | **about $9.40** |
| Seeds 1–2 (already running) | about 11 h | about $5.60 |

Credit on 2026-11-23 10:30 UTC: $8.20. **About $7 more credit is needed** ($15 with margin).

## Order

1. A now (queued beside the seeds).
2. C's code, then the recording (the longest chain), beside the seeds.
3. B's code while the recording runs; then the noise evals.
4. C's trainings and evals; then E1/E5/E10 under noise.
5. Push everything to GCS, stop the instance (`final-stop` must wait for the new queues).

GPU memory rule: at most 2 simulators + 1 training, or 1 simulator + 2 trainings
(13 camera evals ran out of memory with 3 simulators + 1 training).

## Progress

- **Code (`fbbb462`):** `collect.labels=expert` (smoke `paired-expert-smoke`, 96 samples, ok);
  `dml/noise.py` (pure torch; `noise:` block in `dml/cfg/config.yaml`; hooks: upstream
  `fetch_camera_observations` and `RgbRig.capture`; metrics variant `noise=<kind>-level<n>`);
  `tests/test_noise.py` (12) and the full suite (99) pass on `x4090`.
- **GPU check** (`/workspace/noise_frames.py`, frames in the session scratchpad): the object sits at a
  median 0.49 m from the camera. Occlusion leaves 512 / 407 / 239 unique camera points (of 512) at 10 /
  30 / 50% (**superseded**: counted with the camera-point bug of `c1d16fa`; correct counts are in
  [[plans/Results Inspection]], N1). **Pixel dropout leaves all 512**: farthest-point sampling picks 512 from thousands of
  in-box pixels, so dropout barely changes the depth policy's input. That is a property of the point
  cloud pipeline, worth reporting, not a bug. Depth-noise levels raised to 5 / 10 / 20 mm at 0.5 m,
  since upstream already trains with about 3 mm (0.6% multiplicative).
- **A:** the first try failed (`driver.run` must be `+driver.run` for the depth driver); rerunning as
  queue `depth-early2` (`eval_depth_it{50,100,250}b`, plus `eval_depth_it5000b_dml` to check the dml
  evaluator reproduces 852.8).
- **Queues** (16:50 UTC): `work` (wait for `depth-early2`; record `paired-expert-v1` and
  `paired-expert-heldout-v1`; noise evals, half; wait for `expert-train`; E evals and half their noise
  evals), `noise-b` (wait for `seeds`; the other halves), `expert-train` (wait for the held-out
  recording's MANIFEST, up to 10 h; E1, E5, E10). Job files: `/workspace/{work,noise-b,expert-train}.jobs`.
- **Auto-stop:** tmux `final-stop` runs `/workspace/final_stop_dyn.sh`, which waits for every queue
  listed in `/workspace/stop_wait.txt` (re-read every 2 min) and then stops the instance.
- **Disk:** deleted local copies already in GCS (sizes matched): `pretrain-images-v1.dinov2-l14`,
  `paired-noise-test`, `paired-timing`; and `paired-expert-smoke`. 172 GB free.

### Update 2026-11-23 17:45 UTC (user approved: "Keep those eval and training")

- **A results** (dml evaluator, 500 episodes, mean actions, seed 0; CRR overall / training shapes /
  held-out shapes):

  | Depth-policy checkpoint | Samples seen | CRR | Training shapes | Held-out shapes |
  | --- | --- | --- | --- | --- |
  | iteration 50 | 10.2 M | 424.4 ± 19.1 | 419.0 | 440.9 |
  | iteration 100 | 20.5 M | 406.8 ± 19.7 | 417.0 | 375.6 |
  | iteration 250 | 51 M | 528.8 ± 21.8 | 535.5 | 508.4 |
  | iteration 5,000 (`depth-policy-v1`) | 1.02 B | 829.7 ± 22.1 | 881.0 | 672.3 |

  At the RGB students' budget (12.2 M samples, about iteration 60), copying the expert gives CRR about
  410–425; the RGB students copying the depth policy reach 770–820 at the same budget. Copying the
  expert is much harder, which supports the hypothesis behind C. The dml evaluator's 829.7 for
  iteration 5,000 agrees with upstream's 852.8 within noise (difference about 0.7 SE).
- **Noise design revised:** random dropout barely reaches the depth policy (about 1,075 of 6,912 depth
  pixels fall in upstream's crop box; FPS keeps 512; a max-pooled point network ignores repeats). Main
  shared mask is now **blobs** (clustered holes, radius 0.03 of the view width, about 2 cm at 0.5 m;
  10/30/50% coverage, fresh every frame); occlusion stays; random dropout is secondary at
  10/30/50/80/95% (unique camera points at 80%: 228, at 95%: 57; superseded, see N1 in
  [[plans/Results Inspection]]). Commit `77fc594`.
- **Evaluations now:** 14 conditions per policy (blobs 3, occlusion 3, own-sensor 3, dropout 5) ×
  7 policies = 98; E policies: 6 plain + 3 × 14 = 42 noise. 146 in all, in queues `noise-a` (after
  `record`) and `noise-b2` (after `seeds`), main comparisons first. The earlier `work` and `noise-b`
  queues were stopped before running anything; `record` holds the two expert recordings.
- **Infra fix (`2a12c2f`):** `queue ls`/`run_active` looked up tmux sessions with `=name`, which
  `list-panes` resolves by prefix; now `=name:`.

### Done 2026-11-24

All 146 evaluations, the two expert recordings and E1/E5/E10 finished without failures (first stop
15:46 UTC; after the fix reruns, `x4090` stopped 21:17 UTC, credit $17.58). Results: [[project/Current State]] ("Perception noise and expert labels").
- The 28 depth-side noise evaluations (depth policy, E10) were invalid: a lost depth pixel read 0, a
  point at the camera, inside upstream's crop box, which FPS always kept (CRR ≈ −15 everywhere). Fixed in
  `c1d16fa` (NaN for lost pixels; short clouds padded by repetition) and rerun as `*-noisefix_*` (queues
  `fix-a/b/c`, 16:00–17:41 UTC); `eval_depth_clean_fix` 842.7 confirms clean behaviour is unchanged.
- The datasets were not covered by `all_pushed` (it uploads run outputs only): `data push` of
  `paired-expert-v1` (104 GB) and `paired-expert-heldout-v1` (3.3 GB), verified by a dry-run rsync with
  nothing left to copy.
- Lost time: a `wait_push` job polled `tmux has-session` for the push's `train-*` session, which stays
  after its job ends, so the auto-stop waited about 3.5 h until released by hand. Wait on the run's
  exit file or `queue ls` state, not on the tmux session.
