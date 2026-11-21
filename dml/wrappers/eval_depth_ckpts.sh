#!/usr/bin/env bash
# Evaluate a depth-policy BC run's checkpoints while it trains (Experiment Plan step 5), for a queue job.
#
#   eval_depth_ckpts.sh RUN_PATTERN ITER [ITER...]
#
# RUN_PATTERN: the BC run's id or a suffix (e.g. train_depth-policy-v1_s0); the newest matching run
# under /workspace/checkpoints is used. For each ITER in turn, waits for model_bc_<ITER>.pth, then starts
# its evaluation (paper protocol, 500 episodes over all 16 shapes, mean actions, seed 0) as its own
# queue `eval-<run>-it<ITER>` with --stop-instance, so each evaluation is a separate run with its own
# metrics.json. Every queue skips the stop while another run is active, so the last to finish stops
# the instance. Gives up on the remaining iterations once the BC run has ended without them.
set -euo pipefail
PAT=${1:?usage: eval_depth_ckpts.sh RUN_PATTERN ITER [ITER...]}
shift
ROOT=/workspace/checkpoints
for _ in $(seq 60); do
  run_dir=$(ls -d "$ROOT"/*"$PAT" 2>/dev/null | sort | tail -1 || true)
  [ -n "$run_dir" ] && break
  sleep 10
done
[ -n "$run_dir" ] || { echo "no run matching $PAT in $ROOT" >&2; exit 1; }
RUN=$(basename "$run_dir")
cd "$(dirname "$0")/../.."
for it in "$@"; do
  ck="$run_dir/model_bc_$it.pth"
  while [ ! -f "$ck" ]; do
    if [ -f "/workspace/outputs/$RUN/metadata/exit.json" ]; then
      echo "$RUN ended before iteration $it; no more evaluations"; exit 0
    fi
    sleep 60
  done
  sleep 30  # the save may still be writing
  jobs="/workspace/runtime/eval-$RUN-it$it.jobs"
  echo "eval_depth_${PAT}_it$it python -m dml.stages.evaluate exp=R1 driver=depth_policy_v1 task=axis_x_pc +driver.run=$RUN driver.checkpoint=model_bc_$it.pth evaluate.episodes=500 seed=0" > "$jobs"
  queue --name "eval-$RUN-it$it" --ckpt-auto 600 --stop-instance "$jobs"
done
