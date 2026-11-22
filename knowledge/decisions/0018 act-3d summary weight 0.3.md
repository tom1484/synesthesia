# 0018 act-3d summary weight 0.3

Date: 2026-11-22. Status: decided by the rule set before the sweep ([[experiments/Experiment Plan]] step 9:
"a short sweep with `enc-dino` on training shapes, then stays fixed").

## Decision

`policy.summary_weight=0.3` for every `act-3d` policy (#2, #4, #6, #8, #9 of
[[decisions/0017 Starting policy table, recording noise and a matched-budget depth control]]).

## Sweep

`enc-dino`, `act-3d`, fine-tuned, 5 epochs on `paired-data-v1`, seed 0; evaluated with the paper protocol
(500 episodes, all 16 shapes, mean actions, `task=axis_x_pc`). Selection: CRR on the 12 training shapes
only (per-shape results; held-out shapes obj5, obj10, obj12, obj14 excluded), fixed before the sweep ran.

| Weight | Val BC | Summary cos distance | CRR | Training shapes (377 episodes) | Held-out (123) | Turns |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 0.0825 | 0.197 | 807.6 | 837.3 | 716.4 | 7.42 |
| **0.3** | 0.0858 | 0.066 | **837.8** | **864.3** | 756.3 | 7.68 |
| 1.0 | 0.0896 | 0.043 | 828.2 | 842.8 | 783.1 | 7.60 |
| 3.0 | 0.0942 | 0.032 | 831.7 | 851.9 | 769.7 | 7.62 |

Runs: `20261122-{164026,164059}-train_rgb_dino_act-3d-w0.{1,3}-sweep_s0`,
`20261122-{180524,184250}-train_rgb_dino_act-3d-w{1p0,3p0}-sweep_s0`, evals `*-eval_rgb_dino_act-3d-w*-sweep_s0`.

## Caveats

- The four training-shape CRRs lie within about one standard error (CRR std about 500, so about 26 over
  377 episodes) of each other: the sweep shows the weight hardly matters in 0.1–3, not that 0.3 is best.
- For reference at 20 epochs with `act`: `enc-dino` 802.1 (training shapes 828.6), no encoder 819.2
  (850.5). Every 5-epoch `act-3d` run is at or above `enc-dino` with `act` at 20 epochs.
- The sweep runs were started by a broken queue (dotted names, fixed in `0d6915f`); w0.1 and w0.3 trained
  with three jobs sharing the GPU, which changes speed, not results.
