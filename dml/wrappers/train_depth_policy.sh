#!/usr/bin/env bash
# depth-policy (Experiment Plan step 5): upstream's behavior cloning (scripts/bc_axis.sh,
# distill_bc_warmup.py) of the expert's actions from expert-demos, with the depth-and-touch PointNet
# student (multi-modality-plus: 808 points = 512 camera + 168 hand + 128 touch). Checkpoints and
# TensorBoard go to the run's checkpoint directory instead of the project tree.
#
#   train_depth_policy.sh CKPT_DIR DATASET ITERATIONS [extra hydra overrides...]
#
#   DATASET     /workspace/datasets/<DATASET>, teacher_batch_*.pt files, upstream's or the compact format
#   ITERATIONS  BC iterations; each loads 4 random files (204,800 transitions) and makes one pass of
#               128 minibatches (distill_bc_warmup.py update). A checkpoint model_bc_<it>.pth every
#               distill.learn.save_interval (50) iterations, and at the end.
# The environment is built (upstream needs its spaces) but never stepped.
# ABLATION (environment variable, default multi-modality-plus) sets distill.ablation_mode: no-pc trains
# upstream's student without the point cloud (the same MLP on the student observation; analysis G4).
# Example: train --name train_depth-policy_s0 -- dml/wrappers/train_depth_policy.sh {CKPT_DIR} expert-demos-v1 2000
set -euo pipefail
CKPT_DIR=${1:?usage: train_depth_policy.sh CKPT_DIR DATASET ITERATIONS [overrides...]}
DATASET=${2:?}; ITERS=${3:?}
shift 3
DATA=/workspace/datasets/$DATASET
ls "$DATA"/teacher_batch_*.pt >/dev/null 2>&1 || { echo "no teacher_batch_*.pt in $DATA" >&2; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.."
mkdir -p "$CKPT_DIR"
exec python ./isaacgymenvs/train_distillation.py headless=True \
  task.env.legacy_obs=False distill.bc_training=warmup \
  task.env.objSet=C task.env.is_distillation=True \
  task=AllegroArmMOAR task.env.numEnvs=64 \
  train.params.config.minibatch_size=1024 \
  train.params.config.central_value_config.minibatch_size=1024 \
  task.env.observationType=full_stack_pointcloud \
  task.env.ablation_mode=multi-modality-plus distill.ablation_mode="${ABLATION:-multi-modality-plus}" \
  distill.teacher_data_dir="$DATA" distill.student_logdir="$CKPT_DIR" \
  distill.learn.max_iterations="$ITERS" \
  train.params.config.user_prefix=depth-policy experiment=depth-policy \
  wandb_activate=True wandb_project="${WANDB_PROJECT:-dml-final}" wandb_name="${MLINFRA_RUN_ID:-depth-policy}" \
  "$@"
