# syntax=docker/dockerfile:1.7
#
# Remote ML environment for Vast.ai GPU instances (Isaac Gym Preview 4 stack).
#
# Build context is infra/ (see infra/scripts/build-image). The image holds no
# project source, no credentials and no Isaac Gym binaries: Isaac Gym is
# installed at instance init from your own archive (infra/remote/bin/ws-init).
#
# Everything is pinned: base image by digest, apt by a dated Ubuntu archive
# snapshot, conda/pip by the lockfiles in docker/locks/.

ARG UBUNTU_IMAGE=ubuntu:22.04@sha256:e0f80c829509ef4df9e76bd8944eb7b8ec25cbb379b112a7f9448b2c77a77c9b
ARG MICROMAMBA_IMAGE=mambaorg/micromamba:1.5.10@sha256:e3797091302382ea841498bc93a7b0a50f7c1448333d5e946d2d1608d0c5f43d

FROM ${MICROMAMBA_IMAGE} AS micromamba

FROM ${UBUNTU_IMAGE}

ARG UBUNTU_SNAPSHOT=20261020T000000Z
ARG GCLOUD_VERSION=590.0.0
ARG GCLOUD_SHA256=1503a6fcda689d1e1013a421e2c85850e7f58382c0be7064877b5e1a1038bc64

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Etc/UTC

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# The base image has no CA bundle; borrow the pinned micromamba image's bundle
# for the HTTPS downloads below until apt installs ca-certificates.
COPY --from=micromamba /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt

# --- Python ML environment from lockfiles (first: slowest layer, changes least)
COPY --from=micromamba /bin/micromamba /usr/local/bin/micromamba
ENV MAMBA_ROOT_PREFIX=/opt/conda \
    MLINFRA_ENV=/opt/conda/envs/rl
COPY docker/locks/ /tmp/locks/
RUN micromamba create -y -q -p "$MLINFRA_ENV" -f /tmp/locks/conda-linux-64.lock \
 && "$MLINFRA_ENV/bin/python" -m pip install --no-cache-dir --no-deps -r /tmp/locks/pip.lock.txt \
 && "$MLINFRA_ENV/bin/python" -m pip check \
 && micromamba clean -afy \
 && rm -rf /tmp/locks \
 # Isaac Gym's gym_38.so links libpython3.8.so.1.0. Expose only that library
 # system-wide; putting the whole env lib dir on LD_LIBRARY_PATH would shadow
 # system libssl/libcurl for git and ssh.
 && ln -s "$MLINFRA_ENV/lib/libpython3.8.so.1.0" /usr/local/lib/libpython3.8.so.1.0 \
 && ldconfig
ENV PATH=$MLINFRA_ENV/bin:$PATH

# --- Feature-extraction environment (Python 3.11) for frozen vision foundation
# models that need a newer Python than Isaac Gym allows. It is not on PATH; run it
# as `python-feat`. Its own lock directory keeps the layer above cached when it changes.
ENV MLINFRA_FEAT_ENV=/opt/conda/envs/feat
COPY docker/locks-feat/ /tmp/locks-feat/
RUN micromamba create -y -q -p "$MLINFRA_FEAT_ENV" -f /tmp/locks-feat/conda-linux-64.lock \
 && "$MLINFRA_FEAT_ENV/bin/python" -m pip install --no-cache-dir --no-deps -r /tmp/locks-feat/pip.lock.txt \
 && "$MLINFRA_FEAT_ENV/bin/python" -m pip check \
 && micromamba clean -afy \
 && rm -rf /tmp/locks-feat \
 && ln -s "$MLINFRA_FEAT_ENV/bin/python" /usr/local/bin/python-feat

# --- System packages (from a dated archive snapshot, so rebuilds are identical)
RUN sed -i \
      -e "s#http://archive.ubuntu.com/ubuntu/#http://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#g" \
      -e "s#http://security.ubuntu.com/ubuntu/#http://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#g" \
      /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      # remote development. No openssh-server: installing it here would bake one
      # set of SSH host keys into the public image. Vast's ssh launch mode
      # installs it per instance, generating fresh host keys.
      ca-certificates curl wget git git-lfs openssh-client rsync \
      tmux sudo less vim nano htop jq unzip zip pigz bzip2 xz-utils procps psmisc \
      iproute2 lsof file patch inotify-tools \
      # gymtorch is JIT-compiled with g++ on first import
      build-essential \
      # Isaac Gym / Open3D runtime libraries (headless GPU + Vulkan camera sensors)
      libgl1 libegl1 libglib2.0-0 libgomp1 libvulkan1 vulkan-tools \
      libx11-6 libxext6 libxrender1 libsm6 libxcursor1 libxrandr2 libxinerama1 libxi6 \
      # macOS ssh clients forward LC_ALL=en_US.UTF-8; provide it to avoid locale errors
      locales \
 && locale-gen en_US.UTF-8 \
 && rm -rf /var/lib/apt/lists/*

# Let the NVIDIA container runtime mount graphics libraries for Vulkan/EGL
# (camera sensors). Compute-only training does not need them.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all
COPY docker/files/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json
COPY docker/files/10_nvidia.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# --- Google Cloud CLI (gcloud storage), pinned tarball verified by sha256
RUN curl -fsSL -o /tmp/gcloud.tgz \
      "https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-${GCLOUD_VERSION}-linux-x86_64.tar.gz" \
 && echo "${GCLOUD_SHA256}  /tmp/gcloud.tgz" | sha256sum -c - \
 && tar -xzf /tmp/gcloud.tgz -C /opt \
 && rm /tmp/gcloud.tgz \
 && /opt/google-cloud-sdk/install.sh --quiet --usage-reporting=false --path-update=false --command-completion=false \
 && rm -rf /opt/google-cloud-sdk/.install/.backup \
 && /opt/google-cloud-sdk/bin/gcloud config set --installation component_manager/disable_update_check true
ENV PATH=/opt/google-cloud-sdk/bin:$PATH

# --- Remote tooling (ckpt, data, train, ws-init, ...) and shell setup
COPY remote/ /opt/mlinfra/
RUN chmod +x /opt/mlinfra/bin/* \
 && ln -s /opt/mlinfra/profile.sh /etc/profile.d/mlinfra.sh \
 && echo '[ -f /opt/mlinfra/profile.sh ] && . /opt/mlinfra/profile.sh' >> /root/.bashrc \
 # Vast attaches SSH logins to tmux unless this file exists; training sessions
 # are managed explicitly by `train`, so plain shells avoid nested tmux.
 && touch /root/.no_auto_tmux \
 && mkdir -p /workspace/project /workspace/datasets /workspace/pretrained \
             /workspace/checkpoints /workspace/outputs /workspace/runtime

ARG IMAGE_VERSION=dev
ENV MLINFRA_IMAGE_VERSION=${IMAGE_VERSION}
LABEL org.opencontainers.image.title="mlinfra isaacgym env" \
      org.opencontainers.image.description="Python 3.8, PyTorch 2.3.1/CUDA 12.1, PyTorch3D 0.7.8 for Isaac Gym Preview 4 (Isaac Gym not included); Python 3.11 feature-extraction env (python-feat)" \
      org.opencontainers.image.version=${IMAGE_VERSION}

WORKDIR /workspace
CMD ["bash"]
