#!/usr/bin/env bash
# Run a command once other runs have ended successfully: a job in one queue that depends on runs in
# another (an evaluation after its training, trainings after a recording).
#
#   after.sh [--any] NAME... -- CMD...
#
# NAME is a run name (the RUN_ID without its timestamp); the latest /workspace/outputs/*-NAME counts.
# Waits for its metadata/exit.json (written by `train` when the run ends), checking every minute.
# Exits 3 without running CMD if a named run failed, so a queue moves on instead of waiting forever;
# with --any, runs CMD once the named runs have ended, whatever their exit codes (to wait for a GPU
# to free up rather than for a result).
set -euo pipefail
any=0
[ "${1:-}" = "--any" ] && { any=1; shift; }
names=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do names+=("$1"); shift; done
[ "${1:-}" = "--" ] && [ $# -ge 2 ] || { echo "usage: after.sh NAME... -- CMD..." >&2; exit 2; }
shift
for n in "${names[@]}"; do
  echo "after.sh: waiting for $n"
  while :; do
    d=$(ls -d /workspace/outputs/*-"$n" 2>/dev/null | tail -1 || true)
    [ -n "$d" ] && [ -f "$d/metadata/exit.json" ] && break
    sleep 60
  done
  if [ $any = 0 ] && ! grep -q '"exit_code": 0' "$d/metadata/exit.json"; then
    echo "after.sh: $n failed: $(cat "$d/metadata/exit.json")" >&2
    exit 3
  fi
  echo "after.sh: $n ended ($(basename "$d"))"
done
exec "$@"
