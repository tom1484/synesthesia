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

- **At the measured rate, upstream's full budget takes about 117 h (4.9 days), about $25 on this
  3090.** This is probably an overestimate (see the next bullets).
- **The GPU is not the bottleneck.**
  - Doubling the envs raised throughput only 9%, and the GPU was idle about 90% of the time.
  - Environment stepping takes 96% of the wall time and the PPO update 4% (`fps step` against
    `fps total`).
- **The likely cost is resets.** `reset_idx` (`isaacgymenvs/tasks/allegro_arm_morb_axis.py`) loops
  over the resetting envs in Python. For each one it makes about six simulator calls to re-randomize
  mass and friction. Two more loops index GPU tensors one env at a time; `env_ids` is a GPU tensor, so
  every one of those operations also waits for the GPU. Early on, objects fall quickly and many envs
  reset at every step.
  - Consistent with this, throughput at 8192 envs climbed to about 7,750 steps/s in the last quarter of
    the run, as the reward rose (episodes get longer, so there are fewer resets).
  - Not yet confirmed by a profile.
- **8192 envs fit on a 12 GB card** (8.4 GB peak). If the CPU-side Python sets the speed, an RTX 3060
  may run R1 about as fast as the 3090, at 40% of the price. Not measured: `dev`'s 3060 was unavailable.
- **Learning works at full scale:** the best reward rose from 2.1 to 26.4 in 60 epochs. R0 reached 16.5
  in 50 epochs at 512 envs.

## Options before the full run

1. **Profile one short run** (py-spy or cProfile, about 15 min) to confirm where the time goes.
2. **Vectorize the per-env loops in `reset_idx`** if the profile confirms them. Batched GPU indexing
   replaces the element-by-element loops. The randomization stays the same, but the random number
   stream changes. The per-actor property calls are inherent to the Isaac Gym API, but they can skip
   the GPU syncs.
3. **Run on the cheapest card that fits 8192 envs.** Keep the best checkpoint as the reward plateaus,
   instead of always running 20,100 epochs.
