# Shell environment for mlinfra remote instances.
# Sourced from /etc/profile.d (login shells) and ~/.bashrc (VS Code, tmux).
export MAMBA_ROOT_PREFIX=/opt/conda
export MLINFRA_ENV=/opt/conda/envs/rl
export MLINFRA_FEAT_ENV=/opt/conda/envs/feat   # feature extraction (Python 3.11); run as python-feat
export HF_HOME=/workspace/pretrained/hf        # Hugging Face model cache on the workspace disk
export MLINFRA_HOME=/opt/mlinfra
export WORKSPACE=/workspace
export CLOUDSDK_CONFIG=/workspace/runtime/gcloud
for _d in /opt/google-cloud-sdk/bin "$MLINFRA_ENV/bin" /opt/mlinfra/bin; do
  case ":$PATH:" in *":$_d:"*) ;; *) PATH="$_d:$PATH" ;; esac
done
export PATH; unset _d
# Per-instance settings written by the local `gpu` CLI (bucket, project, alias).
if [ -f /workspace/runtime/instance.env ]; then
  set -a; . /workspace/runtime/instance.env; set +a
fi
