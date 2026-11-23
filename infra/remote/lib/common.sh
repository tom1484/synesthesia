# Shared helpers for mlinfra remote commands. Source, don't execute.
set -euo pipefail
. /opt/mlinfra/profile.sh

RUNTIME=/workspace/runtime
PROJECT_DIR=/workspace/project
CKPT_ROOT=/workspace/checkpoints
OUT_ROOT=/workspace/outputs
mkdir -p "$RUNTIME/locks" "$RUNTIME/status"

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

need_gcs() {
  [ -n "${MLINFRA_GCS_PREFIX:-}" ] ||
    die "GCS is not configured on this instance. Set gcs.bucket in infra/config.yaml locally, then run: gpu init ${MLINFRA_ALIAS:-<alias>}"
  gcs_authed ||
    die "No GCS credentials on this instance. Run locally: gpu init ${MLINFRA_ALIAS:-<alias>}"
}

gcs_authed() { [ -n "$(gcloud auth list --format='value(account)' 2>/dev/null)" ]; }

# A run is active while its tmux session exists and the training process in it
# is alive (sessions are kept after exit so the final output stays visible).
run_active() {
  [ "$(tmux list-panes -t "=train-$1:" -F '#{pane_dead}' 2>/dev/null | head -n1)" = 0 ]
}

# Resolve a run id: exact name, unique prefix, or "latest" (newest local run).
resolve_run() {
  local want="${1:-latest}" matches
  if [ "$want" = latest ]; then
    matches=$(ls -1t "$OUT_ROOT" 2>/dev/null | head -n1)
    [ -n "$matches" ] || die "no local runs in $OUT_ROOT"
    echo "$matches"; return
  fi
  if [ -d "$OUT_ROOT/$want" ] || [ -d "$CKPT_ROOT/$want" ]; then echo "$want"; return; fi
  matches=$( { ls -1 "$OUT_ROOT"; ls -1 "$CKPT_ROOT"; } 2>/dev/null | grep "^$want" | sort -u || true)
  case $(printf '%s' "$matches" | grep -c . || true) in
    0) echo "$want" ;;  # may exist only in GCS (ckpt pull)
    1) echo "$matches" ;;
    *) die "run prefix '$want' is ambiguous: $(echo $matches)" ;;
  esac
}

run_gcs() { echo "$MLINFRA_GCS_PREFIX/experiments/$1"; }
