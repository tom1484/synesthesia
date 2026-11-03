# R1 Privileged teacher

The x-axis rotation teacher trained with PPO on privileged state, over all 16 shapes of set `C`
([[decisions/0007 Rotate about the x axis]], [[decisions/0008 Hold out one shape per family]]). It produces
D0, and drives recordings until P0 exists. Matrix row: [[experiments/Experiment Matrix]] R1.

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
- **Learning works at full scale:** the best reward rose from 2.1 to 26.4 in 60 epochs. R0 reached 16.5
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

## Plan for the full run

1. Run on a 3090 (or faster) host with a fast CPU: `r1b`, if its GPU is still free.
2. Upstream's settings via `scripts/teacher_axis.sh` (W&B on), under `queue --ckpt-auto 600
   --stop-instance`.
3. Keep the best checkpoint as the reward plateaus, instead of always running 20,100 epochs.

## Full run (2026-11-01 to 2026-11-03)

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
  Which of these dominates is not logged; an evaluation should count them before R1 drives D0.
- **Throughput held:** 22.3k env-steps/s in the last epoch with PPO updates included.
- Result: pending.
