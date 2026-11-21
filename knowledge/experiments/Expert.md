# Expert

The expert: an x-axis rotation policy trained with PPO on exact simulator state (object pose,
contacts), over all 16 shapes of set `C` ([[decisions/0007 Rotate about the x axis]],
[[decisions/0008 Hold out one shape per family]]). It is not a compared method: it records the
demonstrations the depth policy learns from, and drives the pretraining-image recordings. Steps 1–2 of
[[experiments/Experiment Plan]].

| Name | What | Old label (kept in run IDs) |
| --- | --- | --- |
| `expert-smoke` | 50-epoch smoke run at 512 envs, `pretrained/privteacher-axis-x-smoke` | R0 |
| `expert-v1` | the full run below; fails after about two turns | R1 |
| `expert-v2` | the retrain, see [Next](#next-expert-v2) | — |

## Design

Upstream's `scripts/teacher_axis.sh`, unchanged: `task=AllegroArmMOAR task.env.axis=x
task.env.objSet=C`, 8192 envs, minibatch 16384 (actor and critic), horizon 16, 4 mini-epochs,
`max_epochs` 20,100 (`isaacgymenvs/cfg/train/AllegroArmMOARPPO.yaml`). That budget is
8192 × 16 × 20,100 = 2.63 billion env-steps. Upstream doesn't say how many epochs its teacher
actually needed.

## Cost estimate (2026-10-31)

`dev` was unavailable (its GPU was rented by someone else), so the user chose to rent an RTX 3090
(24 GB, $0.217/hr, Hungary, 21 CPUs) as instance `r1`. Two timed runs with upstream's settings, through
`infra/smoke/teacher_axis_smoke.sh` (`NUM_ENVS`, `MINIBATCH=16384`, `MAX_ITERATIONS`), queued with
`queue --stop-instance`. GPU memory and utilization were sampled every 5 s.

| Run | Envs | Epochs | Env-steps/s (median, epochs 6+) | Peak GPU memory | Median GPU utilization | Best reward |
| --- | --- | --- | --- | --- | --- | --- |
| `20261031-234741-R1-cost-n4096` | 4096 | 40 | 5,715 (5,436–6,834) | 6.0 GB | 15% | 2.9 → 18.6 |
| `20261031-235603-R1-cost-n8192` | 8192 | 60 | 6,235 (4,924–8,243) | 8.4 GB | 7% | 2.1 → 26.4 |

Both exited 0, and both are in GCS with their `artifacts/gpu.csv`.

- At that rate, upstream's full budget takes about 117 h (4.9 days), about $25 on this 3090.
- The GPU was idle about 90% of the time, and environment stepping took 96% of the wall time
  (`fps step` against `fps total`).
- **Correction (2026-11-01):** the cause was mostly `r1`'s host CPU, a 2016 Xeon E5-2683 v4. On a host
  with a fast CPU the same unpatched code runs 2.5 times as fast (next section). Per-env Python loops
  in `reset_idx` did cost time, as suspected.
- **Learning works at full scale:** the best reward rose from 2.1 to 26.4 in 60 epochs. `expert-smoke` reached 16.5
  in 50 epochs at 512 envs.

## Profile and reset patch (2026-11-01)

The user chose to profile and fix the resets before the full run. `r1` and `dev` could not start (both
GPUs rented by others), so the work ran on a new instance `r1b`: RTX 3090 24 GB with an i7-13700K
(24 CPUs), Colorado, $0.258/hr. (A first `r1b` in Türkiye never finished pulling the image and was
destroyed.) All runs use upstream's settings at 8192 envs through `infra/smoke/teacher_axis_smoke.sh`.

| Run | Code | Epochs | Env-steps/s (median, epochs 6+) | Peak GPU memory | Median GPU utilization | Best reward |
| --- | --- | --- | --- | --- | --- | --- |
| `20261101-050454-R1-time-base` | upstream (`9236c4a`) | 40 | 15,627 (14,758–17,259) | 8.4 GB | 75% | 0.9 → 20.2 |
| `20261101-051555-R1-time-patch` | patched (`ea47373`) | 40 | 22,533 (21,437–23,601) | 8.4 GB | 92% | 2.6 → 20.1 |

**Profiles** (`py-spy`, 50 Hz, idle included, 20 epochs; `artifacts/pyspy-raw.txt` of
`20261101-050117-R1-prof-base` and `20261101-051318-R1-prof-patch`). Shares of the main thread:

| | Upstream | Patched |
| --- | --- | --- |
| Physics (`gym.simulate` and `fetch_results`) | 57% | 79% |
| `reset_idx` | 32% | 8.5% |
| of which: hand-pose overrides written env by env | 19% | 0 |
| of which: the per-env property loop (simulator get/set calls) | 9.6% | 7.5% (setting the hand's shape properties is 4.3%) |
| of which: initial object pose copied env by env | 2.3% | 0 |
| Every env's object mass read from the simulator each step | 1.8% | 0 |
| PPO update (actor-critic and central value) | 3.6% | 4.6% |

**The patch** (`ea47373`, marked `# dml:` in `isaacgymenvs/tasks/allegro_arm_morb_axis.py`):

- copies the resetting env ids to the host once;
- writes each hand-pose override, and the initial object pose, for all resetting envs at once;
- keeps a per-env copy of the object mass, which `reset_idx` updates, instead of reading all 8192
  from the simulator every step;
- reuses the hand's shape properties instead of reading them back right after setting them.

**It changes nothing in the simulation.** `dml/sim/check_resets.py` runs upstream's
`pre_physics_step` and `reset_idx` and then the patched ones, from the same task state and random
generator states, on 1024 envs, with 2–50% of the envs resetting. All 85 task tensors, and every
property `reset_idx` randomizes in the simulator, come out identical, also for `is_test=True`
(`20261101-051242-R1-check-resets`, PASS). Changing upstream's override value by 1e-6 makes the
check fail on `dof_state`; that control ran by hand on `r1b` and is not stored.

**What it means:**

- **The host CPU matters most.** The same 3090 ran the unpatched code at 6,235 env-steps/s with a
  2016 Xeon and 15,627 with an i7-13700K. `gpu list` now shows each offer's CPU model.
- **With the patch, a fast host is GPU-bound** (92% busy), at 22,533 env-steps/s: 1.44 times
  upstream on the same host. Upstream's full budget takes about **32.5 h, about $8.40** on `r1b`.
- **A 3060 would now be slower.** The GPU sets the pace, so a cheaper, slower card no longer runs as
  fast. A faster card (4090) would.
- **Learning is unchanged:** both 40-epoch runs reached a best reward of about 20.

## Full run of `expert-v1` (2026-11-01 to 2026-11-03)

- Run `20261101-171330-R1-full` on `r1b`, commit `4bb3074` (reset patch included), queue `r1-full`
  with `--ckpt-auto 600 --stop-instance`. Started 17:13Z; at about 22.5k env-steps/s the 20,100
  epochs take about 32.5 h.
- Job line: `bash scripts/teacher_axis.sh 0 ++train.params.config.train_dir={CKPT_DIR}
  wandb_project=dml-final wandb_name={RUN_ID}`.
- W&B: https://wandb.ai/cchen3011-georgia-institute-of-technology/dml-final/runs/buh4poft
- Checkpoints: `checkpoints/<RUN>/x-axis/x-axisS1.0_C0.0_M0.0<time>/nn/` in the run's GCS folder.
  The best-reward one is `x-axis*.pth` (overwritten on each new best, from epoch 100).
- First epochs: 20–27k fps, 7.7 GB, GPU 95% busy. Epoch 198 at 17:33:53Z: 6.2 s per epoch with
  PPO updates included, so about 34.5 h for 20,100 epochs. Best reward 47.8 by then.
- The first checkpoint (`x-axis.pth`, 7.1 MB) reached GCS in the 17:33Z upload.
- **Finished** 2026-11-03 02:19:29Z, exit 0, all 20,100 epochs: 33.1 h of training (119,096 s),
  about $8.50 on `r1b`. The queue uploaded the run and stopped `r1b`. 202 checkpoints in GCS.
- **Curves** (TensorBoard `summaries/` in GCS, same on W&B; means over the last 100 epochs):

  | Epoch | Reward | Episode length (steps, limit 500) |
  | --- | --- | --- |
  | 1 | −26.2 | 15.8 |
  | 500 | 71.3 | 99.1 |
  | 1,000 | 101.7 | 111.1 |
  | 2,000 | 118.7 | 89.8 |
  | 5,000 | 130.1 | 97.9 |
  | 10,000 | 145.9 | 149.9 |
  | 15,000 | 193.0 | 118.2 |
  | 20,100 | 204.0 | 116.8 |

- **Best checkpoint:** `nn/x-axis.pth`, saved at the best single-epoch reward 214.6 (epoch 19,452).
- **Not plateaued:** the reward still gained about 7 over the last 2,600 epochs.
- **Episodes still end early:** episode length peaked near 150–160 around epochs 10–12k, then settled
  at about 117 of 500 steps. Early ends are a fall (object more than 0.10 m from its goal), a tilt of
  the object's axis beyond 0.4π, or drift below x = 0.59 m (`compute_hand_reward` in the axis task).
  The evaluation below counts them.
- **Throughput held:** 22.3k env-steps/s in the last epoch with PPO updates included.
- Result: see the evaluation below.

## Evaluation (2026-11-03)

Robot Synesthesia's protocol (arXiv 2312.01853, Table I): 500 episodes of 50 s per policy; it reports
CRR, "the reward our agent obtains in an episode", and TTF, the episode's length in seconds. The paper
doesn't say whether its evaluation uses mean actions or keeps randomization on.

- **Code:** `dml.stages.evaluate exp=R1` (commit `9fca9ed`). Each of 500 envs runs only its first episode,
  so short episodes aren't over-counted. It records reward, length, net rotation about the axis and
  which end conditions fired; every early end was explained by a condition in all runs.
- **Checkpoint:** `expert-v1`'s best checkpoint (`nn/x-axis.pth`, epoch 19,452), read from the training run.
- **Instance:** `eval`, an RTX 3060 in South Korea. A Polish host was destroyed unused: Google blocks
  its location (infra/GUIDE.md, Troubleshooting). About 2 min per run.

| Run | Variant | CRR | TTF (s) | Rotation (turns) | Ended by tilt / drift / fall / timeout |
| --- | --- | --- | --- | --- | --- |
| `20261103-195519-R1-eval-s0` | mean actions, as trained | 208.9 ± 53.2 | 12.8 ± 8.1 | 1.76 | 74% / 38% / 3% / 3% |
| `20261103-195701-R1-eval-s1` | same, seed 1 | 206.9 ± 50.0 | 12.4 ± 7.5 | 1.77 | 74% / 40% / 5% / 3% |
| `20261103-195844-R1-eval-s2` | same, seed 2 | 208.8 ± 51.7 | 12.9 ± 8.5 | 1.78 | 78% / 35% / 4% / 3% |
| `20261103-200029-R1-eval-stoch-s0` | sampled actions | 201.8 ± 55.0 | 12.3 ± 6.8 | 1.72 | 72% / 43% / 4% / 2% |
| `20261103-200214-R1-eval-norand-s0` | randomization off | 215.0 ± 43.1 | 13.3 ± 9.2 | 1.82 | 76% / 34% / 3% / 5% |
| `20261103-200917-R1-eval-rotx180-s0` | start rotated 180° about x | 208.5 | 12.5 | 1.63 | 76% / 37% / 3% / 3% |

± is the spread over episodes. End causes can coincide (17–20% of episodes), so a row can sum to more
than 100%. Seeds change object assignment, start noise and randomization.

- **Against the paper:** over the three seeds, CRR is 208 and TTF 12.7 s. The paper's x-axis policy
  reaches CRR 985.9 ± 174.1 and TTF 45.1 ± 2.6 s, so ours has 0.21× the reward and 0.28× the duration.
  The paper's ± is over 3 trained policies; we have one.
- **Per second, the gap is small:** 16.4 reward/s against the paper's 21.9 (0.75×). The shortfall is
  mostly how long the object stays in the hand.
- **The harness matches training:** sampled actions give 201.8 and 12.3 s, against the training log's
  204 and 11.7 s.
- **Randomization isn't the cause:** with it off, TTF is 13.3 s.
- **Episodes end after about two turns, whatever the object.** Over the 1,500 seeded episodes, 67% end
  between 1.8 and 2.0 turns; 2.4% pass 2.1, and none passes 2.3. Tilt beyond 0.4π ends 75% of them,
  drift toward the arm about 37%. Of the 43 that last 50 s, most stall at about 0.9 turns.
  - `set_obj4_block` is the exception: TTF 25 s at 0.8 turns, the object barely turning.
  - The arm can't be the cause: its 6 joints have limits 1e-5 rad wide, so only the hand moves.
- **The ends track orientation, not how far the object turned.** Every episode starts at the identity
  orientation (`useInitRandomRotation: False`), and the actor observes the object's raw quaternion.
  - To test this, starting the object 180° about x (`task.env.initRotX`, a `# dml:` patch, commit
    `1836523`) moved the ends: 8 shapes now end at about 1.45 turns, the others at about 2.45.
  - In both runs, 80–83% of early ends fall within 0.15 turn of a whole turn from identity, against
    about 30% by chance. That is where the object is back at the orientation every training episode
    starts from.
  - Not explained yet: why some shapes end at the second whole turn and others at the third. Mesh
    symmetry doesn't predict it; `set_obj8_short_block` and `set_obj9_thin_block` share a mesh but
    split. The per-step diagnostic below follows this up.
- **Implication:** more of the same PPO may not fix this; see the diagnostic below.
  - The user chose to retrain (2026-11-19), see [Next](#next-expert-v2).

## Per-step diagnostic (2026-11-04)

Why episodes end near two turns. Each run records every step of every episode
(`evaluate.trace=true`, written to `artifacts/eval/trace.npz`). Some runs also change only how the
policy sees the object's quaternion (`evaluate.obs_rot_x`, `evaluate.obs_quat_wrap`), leaving the
simulation as it is. Code: commits `8c4fb1b`, `62f6696`, `2891cb3`. Instance `trace`, an RTX 3060 in
Quebec. Seed 0 throughout, mean actions, 500 episodes each.

| Run | Policy sees | Object starts | CRR | TTF (s) | Turns | Tilt / drift / fall / timeout |
| --- | --- | --- | --- | --- | --- | --- |
| `20261104-214703-R1-trace-s0` | q | identity | 209.9 ± 51.3 | 13.1 ± 8.9 | 1.77 | 73% / 36% / 3% / 4% |
| `20261104-214914-R1-trace-obsneg-s0` | −q (same orientation) | identity | 0.3 ± 15.2 | 16.2 ± 21.6 | 0.05 | 16% / 70% / 1% / 27% |
| `20261104-215318-R1-trace-obswrap-s0` | ±q with w ≤ 0 once past half a turn | identity | 169.7 ± 50.1 | 12.0 ± 8.8 | 1.52 | 25% / 80% / 14% / 4% |
| `20261104-215125-R1-trace-obsrotx180-s0` | q turned a further 180° about x | identity | 2.9 ± 16.1 | 10.5 ± 18.4 | 0.08 | 30% / 72% / 0% / 16% |
| `20261104-215336-R1-trace-rotx180-obsback-s0` | as if it started at identity | 180° about x | 11.2 ± 17.8 | 35.5 ± 20.4 | 0.13 | 18% / 23% / 3% / 64% |

The first run repeats `20261103-195519-R1-eval-s0` (208.9, 12.8 s): close, though not bit-identical
on another host.

- **The simulator's quaternion is continuous:** no sign flips in 65,023 steps. At one turn the policy
  sees q ≈ −identity (w −0.86 on average). At two turns it sees q ≈ +identity (w +0.72), the exact value
  every training episode starts from.
- **Endings cluster just before two turns:** 80% of early ends fall between 1.8 and 2.1 turns, and 6%
  between 0.8 and 1.2. The fraction of live episodes ending in each tenth of a turn:
  - 0–3% from the start up to 1.8 turns;
  - 25% in 1.8–1.9, 80% in 1.9–2.0 and 75% in 2.0–2.1.
  - The orientation at one and at two turns is the same, but only the second ends episodes.
- **Rotation stalls before both whole turns:** mean angular velocity about x falls to −0.30 rad/s at
  0.8–0.9 turns and to about 0 at 1.7–2.0. After one turn it recovers to +0.6; at two turns the
  episode ends. The 50 s episodes stall at the first of these.
- **How an episode ends:**
  - The object's axis is 40–57° off x for most of the episode; the tilt limit is 72°.
  - Tilt endings come within 3 steps (0.3 s), with tilt rising from about 53° to 76°.
  - Approaching two turns, 75–83% of hand joint targets are within 5% of a limit, against 45–60%
    elsewhere. The targets also saturate during the stall before one turn (61%), so this may be a
    result of the stall rather than its cause.
- **The policy reads q and −q as different orientations.** Given −q, the same orientation with the
  other sign, it barely rotates: 0.05 turns, against 1.77.
- **Re-signing the quaternion mid-episode moves the failure to the change.**
  - `obs_quat_wrap` shows q's sign with w ≤ 0 once an episode has passed half a turn; the sign first
    changes at 1.5 turns.
  - 63% of early ends then fall between 1.5 and 1.7 turns, mostly by drift, and CRR drops to 170.
  - So no rewrite of the observed quaternion at evaluation time gets past two turns.
- **A mismatched orientation stops rotation:** the two 180° mismatches turn 0.08 and 0.13 turns.
- **Reading:**
  - The policy has learned its rotation as a path through the quaternion's 720° cycle, tied to what
    the hand is doing at each point. Every training episode starts at q = +identity, and two turns
    bring the observation back there, mid-rotation, where the policy almost never recovers.
  - Not shown: that the +identity value itself triggers the failure. The hand's state also differs
    at two turns, so these tests can't separate the two.
  - The rotated-start run is consistent with this view. There the policy first sees q as it was half
    a turn into the original run. Its ends at 1.45 and 2.45 turns then fall 0.05 turn before
    q ≈ +identity and q ≈ −identity, the two points where the original run stalls.
- **Implication:** the fix belongs in training, not in a wrapper at evaluation.
  - Random start orientations (`useInitRandomRotation`) would spread episode starts over the
    quaternion cycle, so no single value means "start".
  - An orientation input without the sign ambiguity, such as two rotation-matrix columns, would remove
    it; it changes the teacher's observation, not the student's.
  - Either is a retrain: about 33 h and $8.50 at `expert-v1`'s pace.

## Compute check (2026-11-20)

Step 1 of [[experiments/Experiment Plan]]: does expert training use the machine fully, and would more
environments or a faster GPU finish sooner?

**Stored `expert-v1` records** (`20261101-171330-R1-full` TensorBoard; py-spy profile of
`20261101-051318-R1-prof-patch`):

- Per epoch: 5.58 s stepping the simulation, 0.29 s for the PPO update (95% / 5%). Steady from the
  first to the last 2,000 epochs (median 23,500 env-steps/s while stepping, 22,200 overall).
- 74% of the main thread's samples sit in `gym.simulate` (`vec_task.py:466`), 4.5% in
  `fetch_results`, 8.4% in `reset_idx`.
- The old runs logged no per-core CPU use and no GPU power, so new timing runs measured them.

**Timing runs.** `infra/smoke/teacher_bench.sh` runs upstream's settings (PPO horizon 16, 8 minibatches
per epoch) while `infra/smoke/sample_usage.py` records CPU use per core and per thread, and GPU
utilization, clock and power, every 2 s. Medians exclude the first 60 s and the first 5 epochs.
Instances `b3090` (RTX 3090, i7-12700KF, Virginia, $0.307/hr; power capped at 250 W, PCIe gen 3 ×4)
and `b4090` (RTX 4090, Ryzen 9 9950X3D, South Korea, $0.451/hr; 450 W, PCIe gen 4 ×8), queued with
`queue --stop-instance`. Every run exited 0 with no PhysX buffer overflow.

| Run | GPU | Envs | Env-steps/s | GPU busy | Power / limit | SM clock | GPU memory | Busy CPU cores | Main thread |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261120-012917-bench_expert_n8192_3090` | 3090 | 8,192 | 14,318 | 93% | 85% | 1,980 MHz | 8.4 GB | 1.33 of 20 | 19% |
| `20261120-013601-bench_expert_n16384_3090` | 3090 | 16,384 | 15,169 | 94% | 85% | 1,950 MHz | 13.5 GB | 1.42 | |
| `20261120-014517-bench_expert_n24576_3090` | 3090 | 24,576 | 15,343 | 94% | 84% | 1,950 MHz | 18.6 GB | 1.44 | |
| `20261120-013237-bench_expert_n8192_4090` | 4090 | 8,192 | 28,124 | 90% | 35% | 2,790 MHz | 8.6 GB | 1.43 of 8 | 19% |
| `20261120-013619-bench_expert_n16384_4090` | 4090 | 16,384 | 30,844 | 89% | 37% | 2,790 MHz | 13.7 GB | 1.58 | 21% |
| `20261120-014102-bench_expert_n24576_4090` | 4090 | 24,576 | 30,491 | 90% | 38% | 2,790 MHz | 18.8 GB | 1.65 | |

**What it means:**

- **The CPU is not the limit.** The whole process uses about 1.3–1.7 cores. The main thread is busy
  about 20% of the time and otherwise waits for the GPU; four other threads run at about 30% each.
  More cores would not help. (Before the reset patch the CPU did matter: per-env Python loops made a
  2016 Xeon 2.5 times slower.)
- **Correction (2026-11-20, fix test): single-core speed still matters.** On `fx2` (4090, EPYC 7K62,
  a 2019 server CPU) the same settings ran at 17,300 env-steps/s against 28,100 on `b4090`
  (Ryzen 9 9950X3D). The GPU was 72% busy instead of 90%, and the four worker threads ran at
  40–56% of a core instead of about 28%. The GPU waits on those threads, so a fast desktop CPU is
  worth choosing. Four threads matches PhysX's `num_threads: 4` (`isaacgymenvs/cfg/config.yaml`,
  commented "for CPU PhysX only"); whether raising it helps on GPU PhysX is untested.
- **The GPU's physics is the limit, and it scales with the number of environments.** Doubling or
  tripling the environments raises throughput by only 6–10%, so each epoch takes nearly 2–3 times
  as long. More environments do not finish sooner. The 4090 draws only 35% of its power at full
  clock, so PhysX is bound by something other than arithmetic (memory traffic or the chain of
  dependent kernels); nothing in our code can change that.
- **Per step, the physics is heavy:** 6 simulation steps per control step, 2 substeps each, 8 solver
  iterations, contacts collected on every substep (`AllegroArmMOAR.yaml`). Lowering any of these
  would change the simulation against upstream, so they stay.
- **The GPU and its host matter most.** For upstream's 2.63 billion env-steps:

  | Machine | Env-steps/s | Hours | Cost |
  | --- | --- | --- | --- |
  | `r1b`: 3090, i7-13700K, $0.258/hr | 22,533 | 32.5 | $8.40 |
  | `b3090`: 3090 capped at 250 W on PCIe 3 ×4, $0.307/hr | 14,318 | 51 | $15.70 |
  | `b4090`: 4090, $0.451/hr | 28,124 | 26 | $11.70 |

  Two 3090s can differ by 1.6 times: check the power limit and PCIe link of a rented card
  (`nvidia-smi --query-gpu=power.limit,pcie.link.gen.current,pcie.link.width.current`).
- **Fewer updates:** `expert-v1`'s training reward was still rising at the end. It reached 80% of
  its final value at epoch 12,240 (20.3 h), 90% at 13,785 (22.8 h) and 95% at 14,927 (24.6 h). Its
  curve says nothing safe about `expert-v2`, whose input changes, so the length is decided by
  evaluating checkpoints while it trains.

**Cost of the check:** about $0.50 (two instances for about 40 minutes each).

## Next: `expert-v2`

**Settings from the compute check:** an RTX 4090 at 8,192 environments with upstream's PPO settings,
about 26 h for the full 20,100 epochs. Checkpoints are evaluated with the paper's protocol while it
trains, on a cheap GPU from GCS, and training stops early once turns per episode stop improving.

**The paper and the two-turn failure (checked 2026-11-20):**

- Robot Synesthesia's text (§IV-C1) lists the teacher's input as the hand's joint positions, binary
  touch, the rotation axis, the previous joint targets, and the object's position, velocity, angular
  velocity and shape embedding. **Object orientation is not in that list.** (Fig. 2's caption says
  "object pose"; the text is the more specific.)
- The paper does not state the start orientation, the episode length in training, or any handling
  of quaternions or of several full turns.
- The released code puts the full object pose, quaternion included, in the actor's observation
  (`obj_buf[:, :7]`, `allegro_arm_morb_axis.py` `compute_contact_observations`), and every reset
  starts at the identity orientation (`useInitRandomRotation` is False; when True it randomizes
  about z, not x).

**Fix options in the task** (`# dml:` patches, default off):

- `task.env.hideObjectRot=True`: zeros the quaternion in the actor's observation, as in the paper's
  text. The critic's states keep it. The input size is unchanged.
- `task.env.initRotXRandom=True`: a uniform random start rotation about x at every reset.

## Fix test (2026-11-20)

Two 1,300-epoch runs of `scripts/teacher_axis.sh` (upstream settings, 8,192 envs, seed 0) on RTX 4090s,
each evaluated with the paper's protocol (500 episodes, 50 s, mean actions, identity start,
`evaluate.overrides=["task.env.hideObjectRot=True"]`) at epochs 600 and 1,300 by
`infra/smoke/eval_teacher_ckpt.sh`. `expert-v1`'s checkpoints at the same epochs were evaluated the
same way, without the override.

- `20261120-033534-train_expert-v2-test_s0_hide` (`fx2`, EPYC 7K62, 17,300 env-steps/s, 2.8 h):
  `task.env.hideObjectRot=True`.
- `20261120-034358-train_expert-v2-test_s0_hide-randx` (`fx1`, EPYC 7313P, 23,000 env-steps/s, 2.0 h):
  also `task.env.initRotXRandom=True`.

| Policy | Epoch | CRR | TTF (s) | Turns (held-out / training shapes) | Full 50 s | Early ends at 1.8–2.1 turns |
| --- | --- | --- | --- | --- | --- | --- |
| `expert-v1` (`eval_expert-v1_s0_ep600`) | 600 | 92.4 ± 22.9 | 19.6 ± 15.2 | 0.80 (0.82 / 0.80) | 14% | 0% |
| `expert-v1` (`eval_expert-v1_s0_ep1300`) | 1,300 | 110.7 ± 25.0 | 14.1 ± 12.3 | 0.96 (0.98 / 0.95) | 8% | 0% |
| `expert-v1`, final (`20261103-195519-R1-eval-s0`) | 20,100 | 208.9 | 12.8 | 1.77 | 4% | 80% of early ends |
| hide (`eval_expert-v2-test_s0_hide_ep600`) | 600 | 300.4 ± 209.0 | 29.8 ± 18.2 | 2.96 (2.92 / 2.97) | 36% | 7% |
| hide (`eval_expert-v2-test_s0_hide_ep1300`) | 1,300 | **512.2 ± 240.5** | **38.5 ± 16.5** | **4.66 (4.30 / 4.78)** | **62%** | 7% |
| hide + random start (`…hide-randx_ep600`) | 600 | 219.0 ± 139.4 | 29.9 ± 17.3 | 1.93 (1.72 / 1.99) | 33% | 4% |
| hide + random start (`…hide-randx_ep1300`) | 1,300 | 379.5 ± 172.4 | 38.2 ± 15.7 | 3.35 (3.26 / 3.37) | 55% | 8% |

(Paper, teacher, x axis: CRR 985.9 ± 174.1, TTF 45.1 ± 2.6 s.)

- **Hiding the quaternion removes the wall.** Episodes reach up to 8.4 turns, and early endings no
  longer pile up near two turns. At the same epochs `expert-v1` never passes 1.6 turns: before
  epoch 1,300 it stalls at the first turn, where the quaternion's sign flips.
- **Hide alone beats hide plus random starts** at both epochs (4.66 against 3.35 turns at 1,300).
  One seed each, so the gap may partly be noise, but it is consistent. Random starts make the
  episode starts more varied, which slows learning; evaluation starts at identity either way.
- After 1,300 epochs (6% of upstream's length) the hidden-orientation expert already has 2.5 times
  `expert-v1`'s final reward and 3 times its survival time.
- Bug found: at the last epoch rl_games also writes `last_<name>ep<E>rew[<R>].pth`, whose brackets
  broke the Hydra override; the script now prefers the periodic file and quotes the path (run
  `20261120-054526-…hide-randx_ep1300` failed on it, `20261120-054950-…` is the rerun).
- **Cost:** about $2.30 (`fx1` and `fx2`, destroyed afterwards).

**Chosen for `expert-v2`:** `task.env.hideObjectRot=True` alone, the paper's teacher input. Every
use of `expert-v2` (evaluation, `collect`) must pass the same option.

## `expert-v2` checkpoint evaluation (2026-11-20)

Training run `20261120-082510-train_expert-v2_s0` (`b4090`, still training). Its periodic checkpoints,
pulled from GCS, were evaluated on `work` (RTX 3090) with the paper's protocol (500 episodes, 50 s,
mean actions, identity start, seed 0, `evaluate.overrides=["task.env.hideObjectRot=True"]`) by
`infra/smoke/eval_teacher_ckpt.sh`, as queue `eval-expert-v2` (`--stop-instance`). About 2 min per run.
"Held-out" is the `c-pilot` split's four held-out shapes (123 of the 500 episodes).

| Epoch | Run | CRR | TTF (s) | Turns (held-out / training shapes) | Max turns | Full 50 s | Early ends at 1.8–2.1 turns | Tilt / drift / fall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1,300 | `20261120-182120-eval_expert-v2_s0_ep1300` | 746.5 ± 360.2 | 40.0 ± 17.1 | 6.66 (5.50 / 7.03) | 10.3 | 71% | 3% | 28% / 3% / 1% |
| 2,000 | `20261120-182332-eval_expert-v2_s0_ep2000` | 866.5 ± 375.2 | 41.4 ± 15.9 | 8.03 (7.23 / 8.29) | 11.8 | 74% | 4% | 24% / 1% / 1% |
| 3,000 | `20261120-182515-eval_expert-v2_s0_ep3000` | 952.0 ± 386.0 | 42.1 ± 15.1 | 8.71 (7.99 / 8.94) | 12.5 | 75% | 2% | 24% / 0% / 2% |
| 4,000 | `20261120-182657-eval_expert-v2_s0_ep4000` | 982.6 ± 406.1 | 41.8 ± 15.6 | 9.03 (8.88 / 9.08) | 12.9 | 73% | 2% | 25% / 1% / 2% |
| 5,000 | `20261120-182841-eval_expert-v2_s0_ep5000` | 987.5 ± 431.3 | 40.8 ± 16.3 | 9.08 (8.23 / 9.36) | 13.1 | 71% | 4% | 28% / 0% / 2% |
| 7,000 | `20261120-183417-eval_expert-v2_s0_ep7000` | 1031.5 ± 408.7 | 42.6 ± 15.3 | 9.48 (8.47 / 9.81) | 13.4 | 78% | 3% | 22% / 0% / 1% |
| 7,500 | `20261120-183758-eval_expert-v2_s0_ep7500` | 1031.3 ± 409.5 | 42.9 ± 15.1 | 9.46 (8.37 / 9.81) | 13.2 | 77% | 1% | 22% / 0% / 1% |
| 10,000 | `20261121-000419-eval_expert-v2_s0_ep10000` | 1102.2 ± 360.5 | 44.3 ± 13.3 | 10.15 (9.51 / 10.36) | 13.4 | 81% | 6% | 17% / 2% / 1% |
| 12,000 | `20261121-000529-eval_expert-v2_s0_ep12000` | **1112.4 ± 365.4** | **44.8 ± 13.6** | **10.17 (9.23 / 10.47)** | 13.0 | 85% | 4% | 14% / 2% / 0% |

(Paper, teacher, x axis: CRR 985.9 ± 174.1, TTF 45.1 ± 2.6 s. Its ± is over 3 trained policies; ours
is over episodes, so the spreads are not comparable.) `20261120-183229-eval_expert-v2_s0_ep6000` failed:
rl_games wrote no periodic checkpoint at epoch 6,000 (5,900 and 6,100 exist).

- **It reaches the paper's numbers.** From epoch 4,000 on, CRR is at or above the paper's 985.9; TTF
  is 42–43 s against 45.1. Every episode end is explained; tilt beyond 0.4π ends nearly all early ones.
- **No two-turn wall:** episodes run to 13 turns, and only 1–4% of early ends fall at 1.8–2.1 turns.
- **Gains have flattened:** +116 CRR from 1,300 to 3,000, +35 from 3,000 to 5,000, +44 from 5,000 to
  7,000, 0 from 7,000 to 7,500. With a per-episode spread near 400, one 500-episode run has a
  standard error of about 18, so 5,000 → 7,000 is a small gain and 7,000 → 7,500 none. Turns:
  9.08 → 9.48 → 9.46.
- **Held-out shapes trail by about 1.4 turns** at 7,000 (8.47 against 9.81).
- At epoch 1,300 the full run scores 746.5 against 512.2 for the 1,300-epoch fix-test run with the same
  settings. One seed each; not investigated.
- **Cost:** about $0.10 (`work`, 18:20–18:40 UTC; stopped by the queue).

**Stopped early and promoted (2026-11-21).** The user stopped training at epoch 12,081 (00:03 UTC; it
had run on while the first results were reported). Epochs 10,000 and 12,000 were then evaluated on
`b4090` the same way (rows above): +71 CRR from 7,500 to 10,000, so the run was still improving after
the first look, then +10 from 10,000 to 12,000, within one standard error.

- **`expert-v2` = epoch 12,000**, promoted to `pretrained/expert-v2/model.pth` with `PROVENANCE.json`
  (`data push expert-v2 --pretrained`); `dml/cfg/driver/expert_v2.yaml` reads it.
- Check through the config (`driver=expert_v2`, so `hideObjectRot` comes from `driver.upstream`):
  `20261121-000820-eval_expert-v2_promoted_s0`, CRR 1106.2 ± 366.5, TTF 44.5 ± 13.6 s, close to the
  epoch-12,000 run as repeated evaluations of one checkpoint have been.
- Against the paper: CRR 1.13× its 985.9, TTF 44.8 against 45.1 ± 2.6 s. One trained policy, not 3.
- **Training cost:** about 15.6 h on `b4090` at $0.451/hr, about $7.
