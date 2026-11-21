#!/usr/bin/env bash
# expert-demos (Experiment Plan step 4): upstream's demonstration collection (scripts/collect_axis.sh,
# distill_collect.py) with the expert driving on the 12 training shapes, written straight into a dataset
# directory instead of the project tree.
#
#   collect_expert_demos.sh TEACHER_PTH DATASET WORKER FILES [extra hydra overrides...]
#
#   TEACHER_PTH  the expert's rl_games checkpoint, e.g. /workspace/pretrained/expert-v2/model.pth
#   DATASET      /workspace/datasets/<DATASET>, e.g. expert-demos-v1 (created; must not hold this worker's files)
#   WORKER       worker id; files are teacher_batch_<WORKER>_<k>.pt
#   FILES        number of files; each is 200 steps x 256 envs = 51,200 transitions (the BC trainer
#                assumes exactly that size: distill_bc_warmup.py mini_batch_generator)
#
# One iteration of 200 * FILES steps: distill_collect.py names files by the step index within an
# iteration (teacher_batch_<worker>_<(i-199)/200>.pt), so several iterations would overwrite file 0.
# The expert's own task options (expert-v2: task.env.hideObjectRot=True) go in the extra overrides.
# Files are written in the compact format (compact_demos.py; decision 0016): DML_DEMO_FORMAT=compact-f16
# by default; set it to compact-f32 for exact coordinates, or to empty for upstream's float32 tuples.
# Example (train --name collect_expert-demos_w0 -- ...):
#   dml/wrappers/collect_expert_demos.sh /workspace/pretrained/expert-v2/model.pth expert-demos-v1 0 40 \
#       task.env.hideObjectRot=True
set -euo pipefail
TEACHER=${1:?usage: collect_expert_demos.sh TEACHER_PTH DATASET WORKER FILES [overrides...]}
DATASET=${2:?}; WORKER=${3:?}; FILES=${4:?}
shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/objects.sh"
OUT=/workspace/datasets/$DATASET
mkdir -p "$OUT"
if ls "$OUT"/teacher_batch_"$WORKER"_*.pt >/dev/null 2>&1; then
  echo "$OUT already has worker $WORKER's files; datasets are immutable" >&2; exit 1
fi
[ -f "$TEACHER" ] || { echo "no teacher checkpoint $TEACHER" >&2; exit 1; }
TDIR=$(dirname "$TEACHER"); TNAME=$(basename "$TEACHER" .pth)
cd "$HERE/../.."
export DML_DEMO_FORMAT=${DML_DEMO_FORMAT-compact-f16}
exec python ./isaacgymenvs/train_distillation.py headless=True \
  distill.teacher_data_dir="$OUT" distill.teacher_logdir="$TDIR" distill.teacher_resume="$TNAME" \
  task.env.legacy_obs=False distill.bc_training=collect \
  task.env.objSet=C task.env.is_distillation=True \
  train.params.config.user_prefix=collect-expert-demos task=AllegroArmMOAR \
  task.env.numEnvs=256 train.params.config.minibatch_size=1024 \
  experiment=collect-expert-demos wandb_activate=False task.env.axis=x \
  task.env.observationType=full_stack_pointcloud \
  train.params.config.central_value_config.minibatch_size=1024 \
  distill.worker_id="$WORKER" distill.ablation_mode=multi-modality-plus \
  task.env.ablation_mode=multi-modality-plus \
  distill.learn.nsteps=$((200 * FILES)) distill.learn.max_iterations=1 \
  "task.env.objectSubset=$TRAIN_SHAPES" seed="$WORKER" \
  ++task.env.vectorImaginedPc=True \
  "$@"
