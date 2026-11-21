# 0015 Vectorized point cloud reproduces Open3D's fixed triangles

Date: 2026-11-21. Status: accepted by the agent. Code: `isaacgymenvs/utils/imagined_pc.py`,
`isaacgymenvs/tasks/base/vec_task.py` (`task.env.vectorImaginedPc`), `dml/sim/check_imagined_pc.py`,
`tests/test_imagined_pc.py`. Enabled in `dml/cfg/task/axis_x_pc.yaml` and
`dml/wrappers/collect_expert_demos.sh`.

## Decision

Point-cloud mode builds the depth policy's 168 robot and 128 touch points for every env at once on the
GPU, matching upstream's per-env Open3D loop in distribution, including one quirk: each link's 8 robot
points come from 8 fixed triangles of its mesh, with only the place inside each triangle random.

Open3D's `sample_points_uniformly` (0.18) is not uniform for few points. It walks the triangles in order
with the cumulative area fraction F and fills point k into the first triangle with round(F·N) > k. With
N = 8, point k of a link always lies in the same triangle (checked over 200 calls on `link_1.0`: each
index hit exactly the predicted triangle).

## Why

- The depth policy is trained and evaluated on upstream's points; its inputs must not change
  distribution between recording, training and evaluation, or against the paper's code.
- The live check on the axis task driven by `expert-v2` (run `20261121-002351-check_imagined_pc_v3`,
  64 envs, 8 states, 20 draws of each version): per-point means agree as sampling noise predicts
  (|z| mean 0.811; z std 1.025; 0.032% beyond 4, as Student t with 38 degrees of freedom gives), spreads
  agree (median ratio 1.000), and touch points sit in the same sensors' boxes, in the same order, with
  the same padding, in all 1,134 triggered sensor-states.
- 0.84 ms per call against 260 ms; recording runs 6.8 times faster
  ([[experiments/Experiment Plan]], step 3).

## Alternatives rejected

- **Area-uniform sampling** (triangles drawn in proportion to area): what the function's name promises
  and the first version did. The live check rejected it: per-link means differed beyond noise (|z| mean
  1.76) and spreads were about 5% wider (run `20261121-001751-check_imagined_pc`).
- **Bit-identical output:** would need Open3D's random engine and upstream's Python `random` calls in
  the same order; no consumer needs it.
