#!/usr/bin/env bash
# Timing run for expert training: teacher_axis_smoke.sh with upstream's PPO settings, while
# sample_usage.py records CPU (per core, per thread) and GPU (utilization, clock, power) use.
# The summary goes to the run's artifacts/usage-summary.txt and the log.
#
#   NUM_ENVS=16384 MINIBATCH=32768 MAX_ITERATIONS=40 \
#     train --name bench_expert_n16384 -- infra/smoke/teacher_bench.sh {CKPT_DIR}
#
# Extra arguments go to teacher_axis_smoke.sh as hydra overrides.
set -uo pipefail
CKPT_DIR=${1:?usage: teacher_bench.sh CKPT_DIR [extra hydra overrides...]}
shift
ART=${CKPT_DIR/\/checkpoints\//\/outputs\/}/artifacts
mkdir -p "$ART"
HERE=$(cd "$(dirname "$0")" && pwd)

python3 "$HERE/sample_usage.py" record "$ART" --interval 2 &
SAMPLER=$!
echo "bench: NUM_ENVS=${NUM_ENVS:-512} MINIBATCH=${MINIBATCH:-4096} MAX_ITERATIONS=${MAX_ITERATIONS:-50} extra: $*"
"$HERE/teacher_axis_smoke.sh" "$CKPT_DIR" train.params.config.save_frequency=0 "$@"
CODE=$?
kill "$SAMPLER" 2>/dev/null
wait "$SAMPLER" 2>/dev/null
python3 "$HERE/sample_usage.py" summary "$ART" --skip "${SKIP_SECONDS:-60}"
exit $CODE
