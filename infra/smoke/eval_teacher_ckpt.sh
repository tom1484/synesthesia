#!/usr/bin/env bash
# Evaluate one epoch's checkpoint of an upstream teacher training run with dml.stages.evaluate
# (the paper's protocol), for queue job files where the training run's id isn't known yet.
#
#   eval_teacher_ckpt.sh RUN_PATTERN EPOCH [extra dml overrides...]
#
# RUN_PATTERN: a run id, or a suffix such as train_expert-v2-test_s0_hide; the newest matching
# run under /workspace/checkpoints is used. If none is local and RUN_PATTERN is a full run id, the
# run is pulled from GCS (`ckpt pull`). EPOCH picks rl_games' periodic `last_*_ep_<EPOCH>_*.pth`.
# Example:
#   eval_teacher_ckpt.sh train_expert-v2-test_s0_hide 1300 'evaluate.overrides=[task.env.hideObjectRot=True]'
set -euo pipefail
PAT=${1:?usage: eval_teacher_ckpt.sh RUN_PATTERN EPOCH [overrides...]}
EPOCH=${2:?usage: eval_teacher_ckpt.sh RUN_PATTERN EPOCH [overrides...]}
shift 2
ROOT=/workspace/checkpoints

run_dir=$(ls -d "$ROOT"/*"$PAT" 2>/dev/null | sort | tail -1 || true)
if [ -z "$run_dir" ]; then
  ckpt pull "$PAT"
  run_dir=$ROOT/$PAT
fi
RUN=$(basename "$run_dir")
# The periodic save (last_<name>_ep_<E>_rew_<R>.pth) first; the final epoch's other copy
# (last_<name>ep<E>rew[<R>].pth) only if there is none.
ck=$(cd "$run_dir" && find . -path '*/nn/*' -name "last_*ep_${EPOCH}_*.pth" | sort | tail -1)
[ -n "$ck" ] || ck=$(cd "$run_dir" && find . -path '*/nn/*' -name "last_*ep${EPOCH}rew*.pth" | sort | tail -1)
[ -n "$ck" ] || { echo "no checkpoint for epoch $EPOCH in $run_dir" >&2; ls -R "$run_dir" | tail -20 >&2; exit 1; }
ck=${ck#./}
echo "evaluating $RUN / $ck"
exec python -m dml.stages.evaluate exp=R1 "driver.name=$RUN-ep$EPOCH" "driver.run=$RUN" \
  "driver.checkpoint='$ck'" seed=0 "$@"   # quoted: rl_games names can contain [ ]
