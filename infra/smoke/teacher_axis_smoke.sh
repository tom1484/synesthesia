#!/usr/bin/env bash
# Baseline smoke test: scripts/teacher_axis.sh (headless, state-based x-axis
# rotation teacher) scaled down to fit a small GPU and finish in minutes.
# Differences from upstream: 512 envs (was 8192), minibatch 4096 (was 16384),
# 50 epochs, checkpoint every 10 epochs, W&B off, checkpoints under $CKPT_DIR.
#
# Run on an instance (from /workspace/project):
#   train --name axis-smoke -- infra/smoke/teacher_axis_smoke.sh {CKPT_DIR}
# Resume from a checkpoint by appending: checkpoint=/path/to/nn/<file>.pth
set -euo pipefail
CKPT_DIR=${1:?usage: teacher_axis_smoke.sh CKPT_DIR [extra hydra overrides...]}
shift

NUM_ENVS=${NUM_ENVS:-512}
MINIBATCH=${MINIBATCH:-4096}   # must divide horizon_length(16) * NUM_ENVS
# Optional command prefix, split on spaces, e.g. a profiler:
#   LAUNCHER="py-spy record --idle --format raw -o prof.txt --"
LAUNCHER=${LAUNCHER:-}

exec $LAUNCHER python ./isaacgymenvs/train.py headless=True \
  task.env.objSet=C task=AllegroArmMOAR task.env.axis=x \
  task.env.numEnvs=$NUM_ENVS train.params.config.minibatch_size=$MINIBATCH \
  train.params.config.central_value_config.minibatch_size=$MINIBATCH \
  task.env.observationType=full_stack_pointcloud task.env.legacy_obs=True \
  task.env.ablation_mode=no-pc experiment=x-axis-smoke \
  train.params.config.user_prefix=x-axis-smoke wandb_activate=False \
  max_iterations=${MAX_ITERATIONS:-50} \
  train.params.config.save_frequency=10 train.params.config.save_best_after=10 \
  ++train.params.config.train_dir="$CKPT_DIR" \
  "$@"
