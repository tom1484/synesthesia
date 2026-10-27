# Shell environment for mlinfra remote instances.
# Sourced from /etc/profile.d (login shells) and ~/.bashrc (VS Code, tmux).
export MAMBA_ROOT_PREFIX=/opt/conda
export MLINFRA_ENV=/opt/conda/envs/rl
export MLINFRA_HOME=/opt/mlinfra
export WORKSPACE=/workspace
export CLOUDSDK_CONFIG=/workspace/runtime/gcloud
case ":$PATH:" in
  *":$MLINFRA_ENV/bin:"*) ;;
  *) export PATH="/opt/mlinfra/bin:$MLINFRA_ENV/bin:/opt/google-cloud-sdk/bin:$PATH" ;;
esac
# Per-instance settings written by the local `gpu` CLI (bucket, project, alias).
if [ -f /workspace/runtime/instance.env ]; then
  set -a; . /workspace/runtime/instance.env; set +a
fi
