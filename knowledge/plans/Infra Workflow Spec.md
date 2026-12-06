> Status: **implemented** (see `infra/`). Moved here from `workflow_setup.md` on 2026-10-28.
> Since 2026-12-06 the implementation is ml-infra, a separate repo shared across projects; this project's
> settings are in `mlinfra.yaml` and its usage in `infra/GUIDE.md`.
> This is the original specification. The implementation reference is `infra/README.md`, day-to-day usage is
> `infra/GUIDE.md`, and verified results are in `infra/docs/VALIDATION.md`. Where they differ, the code and those docs win.

# Vast.ai ML Development & Training Environment — Architecture Specification

## 1. Objective

Build a reusable, CLI-first remote ML development and training environment on Vast.ai.

The system should make GPU instances disposable while preserving source code, datasets, checkpoints, and experiment results across instances.

**Initial compatibility target:**

[https://github.com/YingYuan0414/in-hand-rotation](https://github.com/YingYuan0414/in-hand-rotation)

The first milestone is successfully running a baseline training experiment from this repository on a rented Vast.ai GPU.

The architecture should remain reusable for other ML and robot learning projects.

### Core technology choices

| Component                          | Technology                      |
| ---------------------------------- | ------------------------------- |
| Compute provider                   | Vast.ai                         |
| Automated provisioning             | SkyPilot                        |
| Manual provisioning and management | Vast.ai CLI                     |
| Environment                        | Custom Docker image             |
| Dependency reproducibility         | Lockfile with pinned versions   |
| Source control                     | Git                             |
| Code synchronization               | SSH + rsync or equivalent       |
| Persistent data                    | Google Cloud Storage (GCS)      |
| Training I/O                       | Local SSD cache                 |
| Remote development                 | VS Code Remote SSH              |
| Checkpoint management              | Manual and periodic GCS uploads |

## 2. Desired user experience

The primary interface should be a collection of simple commands available in the user's local terminal and remote instance terminal.

The examples below describe the **desired command interface**, not existing commands. The implementation may wrap SkyPilot, Vast CLI, SSH, rsync, and Google Cloud CLI.

### 2.1 Create and connect to machines

```bash
# Find suitable GPUs
gpu list --gpu RTX_4090

# Rent a GPU for development
gpu launch dev --gpu RTX_4090

# Rent another GPU for training
gpu launch train1 --gpu RTX_4090

# List active instances
gpu status

# Connect to a machine
gpu ssh dev

# Open a machine in VS Code
gpu code dev
```

The user should also be able to select a specific Vast.ai offer when desired, rather than always relying on automatic selection.

Instance names such as `dev`, `train1`, and `train2` should act as stable local aliases for managing separate machines.

### 2.2 Synchronize code in either direction

```bash
# Local repository -> remote instance
gpu sync-up dev

# Remote instance -> local repository
gpu sync-down dev

# Synchronize another machine
gpu sync-up train1
```

Supported workflows:

**Workflow A — Local editing**

1. Edit code on the personal computer.
2. Synchronize to the target GPU instance.
3. Run or restart training remotely.

**Workflow B — Remote editing**

1. Connect through VS Code Remote SSH.
2. Edit and test code directly on the GPU instance.
3. Synchronize changes back to the local repository.
4. Continue editing or commit changes locally.

The local Git repository is the primary source repository, but remote edits must be fully supported.

Code synchronization must not automatically delete or overwrite unsynchronized modifications.

### 2.3 Training and checkpoints

Inside a remote machine:

```bash
# Start training interactively
train ...

# Manually upload checkpoints
ckpt push

# Enable periodic checkpoint uploads
ckpt auto --interval 300

# Restore checkpoints from GCS
ckpt pull
```

The precise command names and arguments are implementation choices.

Periodic uploading must be optional. Manual uploads must work independently of any background synchronization service.

Training should continue after the SSH terminal disconnects, using tmux, a process supervisor, or an equivalent mechanism.

### 2.4 Instance lifecycle

```bash
gpu stop train1
gpu start train1
gpu destroy train1
```

All lifecycle actions are manually initiated.

Do not implement automatic instance destruction, automatic GPU switching, or complex job scheduling.

The tools should warn before destructive actions, particularly when local checkpoints or source changes have not been synchronized.

## 3. Architecture overview

The system has four independent layers.

### Layer A — Local development

Runs on the user's personal computer.

Responsibilities:

- Maintain the primary Git repository.
- Build and publish Docker images.
- Manage Vast.ai instances.
- Synchronize source code with remote instances.
- Configure SSH access and VS Code Remote SSH.
- Keep user-specific configuration and credentials.

The local computer does not need an NVIDIA GPU to build the image, but GPU-dependent runtime tests must execute on compatible NVIDIA hardware.

For an Apple Silicon Mac, support building Linux `amd64` images through Docker Buildx.

### Layer B — Remote compute

Each Vast.ai instance uses the custom Docker image.

Responsibilities:

- Run the ML environment.
- Provide an interactive terminal and VS Code workspace.
- Execute simulations and training.
- Cache datasets and pretrained models on local SSD.
- Store temporary checkpoints, logs, and outputs.
- Upload selected artifacts to GCS.

Instances must operate independently. Launching another instance must not modify or interrupt existing instances.

### Layer C — Persistent storage

Google Cloud Storage is the durable storage layer.

It stores:

- Datasets
- Pretrained models
- Training checkpoints
- Experiment results
- Other large artifacts

It should not be used as a live filesystem for every training operation.

The intended data path is:

```text
Google Cloud Storage
        |
        | Download / restore
        v
Remote instance local SSD
        |
        | Simulation / training
        v
Local checkpoints and outputs
        |
        | Manual or periodic upload
        v
Google Cloud Storage
```

Different instances access the same durable objects, but have separate local caches and workspaces.

A live, simultaneously writable shared filesystem is not required.

### Layer D — Orchestration

SkyPilot provides automated GPU selection and cluster lifecycle management.

Vast.ai CLI provides manual offer selection and low-level instance management.

Both must be usable, but they should not independently manage the lifecycle of the same instance.

The implementation should track whether an instance was created through SkyPilot or directly through Vast CLI and route management commands accordingly.

## 4. Remote filesystem structure

Use a predictable layout on each remote instance.

Example:

```text
/workspace/
├── project/               # Editable Git working tree
├── datasets/              # Local dataset cache
├── pretrained/            # Local pretrained model cache
├── checkpoints/           # Local experiment checkpoints
├── outputs/               # Logs, results and artifacts
└── runtime/               # Instance-specific metadata
```

Path names may be changed to fit Vast.ai's container conventions.

Important requirements:

1. Code remains separate from large datasets.
2. Training outputs remain separate from source files.
3. Dataset caches are reconstructible from GCS.
4. All durable training artifacts can be exported to GCS.
5. The workspace is immediately usable after instance initialization.
6. Initialization should be idempotent and should never overwrite existing remote code modifications on restart.

## 5. Docker environment

### 5.1 Baseline compatibility

The Docker image must support the following repository:

[https://github.com/YingYuan0414/in-hand-rotation](https://github.com/YingYuan0414/in-hand-rotation)

Review both the repository's README and `install.md`.

The baseline relies on:

- NVIDIA Isaac Gym Preview 4
- Python 3.8
- PyTorch and CUDA
- PyTorch3D
- Isaac Gym environments
- RL Games
- Hydra
- Simulation and robotics dependencies
- Experiment logging dependencies, including TensorBoard and W&B

The exact versions should be resolved by inspecting the repository, upstream package compatibility, and runtime behavior.

Do not blindly combine the newest package releases.

NVIDIA Isaac Gym Preview 4 is legacy software. Prefer a proven compatible environment over a modern but untested software stack.

The environment must support headless GPU simulation and training.

Account for:

- NVIDIA host driver compatibility
- CUDA runtime compatibility
- GPU architecture compatibility
- CUDA extension compilation
- Graphics/Vulkan dependencies if required
- Container GPU access and shared memory requirements

The baseline's `teacher_baoding.sh` currently specifies `headless=False`, while `teacher_axis.sh` specifies `headless=True`. Ensure the selected test runs without requiring an interactive graphical desktop.

### 5.2 Image construction

The image should contain reusable dependencies but should not permanently include the user's mutable project source code.

Required properties:

- Fully reproducible from committed build configuration.
- Pinned system and Python dependencies.
- Rebuildable on the local computer.
- Published to a Docker registry that Vast.ai can access.
- Identified by immutable version or digest.
- Preconfigured with SSH-compatible development tools and cloud-storage utilities.
- Ready for remote interactive development.
- Validated on a compatible rented GPU.

Use a lockfile approach appropriate for the actual environment, potentially combining Conda and pip dependencies.

Pin external source dependencies or source builds to specific revisions where necessary.

### 5.3 Isaac Gym distribution

Isaac Gym Preview 4 must be acquired through NVIDIA's official distribution under its license terms.

Support a user-supplied installation archive or another license-compliant acquisition procedure.

Do not assume that the simulator package can be redistributed inside a public container image.

If redistribution restrictions prevent bundling it in the published image, implement a reproducible initialization step using a user-controlled installation artifact.

### 5.4 Local and remote environments

The local machine should not require the complete Isaac Gym training stack.

Separate:

- **Local tooling environment:** Docker, SkyPilot, Vast CLI, SSH, synchronization scripts, and cloud management tools.
- **Remote ML environment:** Python, PyTorch, CUDA, Isaac Gym, and training dependencies.

This avoids unnecessary dependency conflicts on the user's personal computer.

## 6. Bidirectional source code synchronization

This is a primary feature, not an optional convenience.

### 6.1 Source-of-truth model

The local repository is the primary Git repository.

Each remote instance has an independent working tree of the same project.

Remote editing is allowed and expected.

Use Git for version history and SSH-based file synchronization for rapidly transferring working-tree changes, including uncommitted edits.

Do not require a Git commit or push for every local-to-remote or remote-to-local synchronization.

### 6.2 Synchronization semantics

Provide two explicit operations:

**Sync up:** Local working tree to a selected remote instance.

**Sync down:** Selected remote working tree to the local repository.

Requirements:

- Transfer changed files incrementally.
- Preserve directory structure.
- Exclude `.git` internals from direct file synchronization.
- Exclude datasets, checkpoints, logs, caches, credentials, and generated outputs.
- Support dry-run or preview.
- Detect when both local and remote copies have changed since their last synchronization.
- Refuse conflicting overwrites unless the user explicitly resolves or overrides them.
- Avoid deleting destination-only files by default.
- Support uncommitted and newly created source files.

Using rsync for data transfer is acceptable, but implement sufficient state tracking or conflict detection to prevent data loss.

Do not use file modification timestamps alone as a complete conflict-resolution mechanism.

If the remote user makes Git commits, provide a documented Git-based procedure to transfer commit history through a Git remote. File synchronization must not attempt to copy `.git` directories.

### 6.3 SkyPilot integration

SkyPilot supports automatically uploading local working directories through its `workdir` mechanism.

However, implicit one-way synchronization may conflict with the requirement to preserve remote VS Code edits.

Therefore, do not rely on repeated automatic `workdir` synchronization as the authoritative two-way sync mechanism.

Prefer explicit synchronization commands controlled by the user.

Ensure launching, reconnecting, and running commands cannot accidentally overwrite unsynchronized remote changes.

### 6.4 Multiple instances

Each remote instance maintains its own working tree.

For example:

```text
Personal computer
    |
    +--- sync-up/down <-> dev
    |
    +--- sync-up/down <-> train1
    |
    +--- sync-up/down <-> train2
```

Changes made on one instance must not silently propagate to another.

The user decides when to synchronize each instance.

If two remote instances have divergent changes, synchronization must preserve those differences until deliberately reconciled.

## 7. Google Cloud Storage integration

### 7.1 Storage organization

Use one configurable GCS bucket with project-specific prefixes.

Suggested structure:

```text
gs://<bucket>/<project>/
├── datasets/
├── pretrained/
├── experiments/
│   ├── experiment-a/
│   │   ├── checkpoints/
│   │   ├── logs/
│   │   ├── artifacts/
│   │   └── metadata/
│   └── experiment-b/
└── shared/
```

Each training run should have a unique identifier to avoid conflicts.

The experiment metadata should record:

- Run identifier
- Git commit or source revision
- Docker image version/digest
- Training command and configuration
- GPU model
- Start time
- Relevant checkpoint locations

Where practical, preserve information about uncommitted source changes used for a run, without automatically committing or publishing them.

### 7.2 Dataset caching

Datasets should be downloaded to the remote SSD before training.

Requirements:

- Explicit dataset restore/download command.
- Skip unchanged files when possible.
- Verify successful downloads.
- Support large datasets.
- Prevent unnecessary repeated transfers.
- Keep source datasets in GCS unchanged by training processes.

Google Cloud CLI (`gcloud storage`) is the preferred default interface.

The implementation may use additional transfer utilities if justified.

### 7.3 Checkpoint uploads

Support two complementary modes.

**Manual mode**

A command running on an instance uploads checkpoints belonging to a selected experiment.

**Automatic mode**

A background process periodically uploads completed checkpoints during training.

Requirements:

- Automatic uploads are optional and configurable per run.
- Upload frequency can be configured.
- Manual uploads remain available at any time.
- Uploads must not interfere with checkpoint writing.
- Avoid uploading partially written checkpoints.
- Avoid unnecessary retransmission of unchanged files.
- Avoid deleting cloud checkpoints by default.
- Detect and report failed uploads.
- Support retrying failed transfers.
- Isolate concurrent experiments using unique GCS prefixes.

Prefer atomic checkpoint creation or another mechanism that reliably identifies completed checkpoint files.

Do not assume that stopping or destroying the instance will allow a final upload to finish.

### 7.4 Checkpoint restoration

A new machine should be able to restore a selected training run and resume training when the baseline supports resumption.

The checkpoint commands should support:

- Listing available checkpoints.
- Downloading checkpoints.
- Selecting an experiment and checkpoint.
- Uploading checkpoints.
- Optionally displaying upload status.

The exact CLI interface is up to the implementation.

## 8. GPU instance management

### 8.1 SkyPilot

Use SkyPilot as the default high-level provisioning system.

It should allow the user to:

- Request a GPU model and GPU count.
- Specify minimum GPU memory if appropriate.
- Specify a price or cost constraint.
- Specify disk capacity.
- Name instances.
- Launch multiple independent instances.
- Connect through SSH.
- Stop, start, and destroy instances manually.

The deployment configuration should reference the versioned custom Docker image.

**Important:** Verify the current SkyPilot Vast provider's custom-image support. Its Vast-specific `create_instance_kwargs.image` mechanism may be required instead of generic `resources.image_id`.

Verify that the selected image and startup configuration preserve SkyPilot's SSH access and initialization behavior.

### 8.2 Vast.ai CLI

Retain the ability to bypass SkyPilot for manual provisioning.

Example use cases:

- Searching marketplace offers.
- Selecting a specific GPU listing.
- Inspecting host characteristics.
- Creating a machine from a selected offer.
- Manually managing an instance.

A Vast CLI-created instance should still support:

- The same Docker image.
- The same remote workspace structure.
- The same GCS operations.
- The same code synchronization interface.
- SSH and VS Code Remote SSH.

Do not assume SkyPilot automatically discovers or adopts manually created Vast instances.

### 8.3 Manual lifecycle control

Do not implement:

- Automatic instance destruction.
- Idle-time termination.
- Complex scheduling.
- Automatic GPU migration.
- Cluster autoscaling.
- Automatic reallocation to cheaper GPUs.

The goal is interactive development and manually managed training.

The user should be able to work on a development instance while another machine continues training independently.

## 9. Remote development

VS Code Remote SSH must be a first-class workflow.

Requirements:

1. Connect using a readable instance alias.
2. Open the project working directory.
3. Edit files directly on the remote machine.
4. Execute Python training or debugging commands in the remote terminal.
5. Access logs and checkpoints.
6. Disconnect without terminating ongoing training.
7. Synchronize modified code back to the personal computer.

The custom container should be compatible with the VS Code Remote SSH server and common Python development extensions.

SSH connection settings should be generated or updated by the local tooling.

The implementation may provide optional SSH port forwarding for TensorBoard or similar tools, without requiring public exposure of monitoring ports.

## 10. Proposed repository organization

Add an infrastructure directory to the project without unnecessarily modifying the research code.

Example:

```text
in-hand-rotation/
├── ... existing project files ...
│
├── infra/
│   ├── docker/
│   │   ├── Dockerfile
│   │   └── dependency-lockfiles/
│   │
│   ├── skypilot/
│   │   └── configs/
│   │
│   ├── scripts/
│   │   ├── build-image
│   │   ├── gpu
│   │   ├── sync-code
│   │   ├── sync-data
│   │   └── checkpoints
│   │
│   ├── config.example.yaml
│   └── README.md
│
└── ...
```

This is a logical organization, not a strict filename requirement.

The implementation may use a single unified CLI instead of multiple scripts.

Prefer simple, maintainable components over a large custom management framework.

Keep user-specific values in an ignored configuration file, including bucket names, local repository paths, instance aliases, and credentials references.

## 11. Security and credentials

Credentials must not be embedded in Docker images or committed to Git.

This includes:

- Vast.ai API keys
- GCS credentials
- Docker registry credentials
- SSH private keys
- W&B API keys

Use scoped permissions for remote GCS access.

Prefer temporary or narrowly scoped credentials wherever practical, particularly because Vast.ai instances may run on independently operated hosts.

If service account keys are necessary, document their risks and use a secure injection mechanism.

A remote instance should not receive more cloud-storage access than its workload requires.

## 12. Implementation priorities

### Phase 1 — Reproducible baseline environment

Deliver:

- Docker image
- Dependency lockfile
- Image build and publish scripts
- Isaac Gym installation mechanism
- Baseline training smoke test
- Documentation of verified compatibility

Success criterion:

A newly rented compatible NVIDIA GPU can run an initial training experiment from `in-hand-rotation` without interactive dependency installation.

Use the repository's `teacher_baoding.sh` or `teacher_axis.sh` as a starting point. Reduce the number of simulated environments for the initial smoke test and disable optional online logging if needed.

After validating basic training, test the additional simulation capabilities required by the intended experiments, including visual/tactile processing where applicable.

### Phase 2 — Remote development and instance management

Deliver:

- SkyPilot configuration
- Vast CLI integration
- Instance launch/connect/stop/start/destroy commands
- VS Code Remote SSH access
- Multiple-instance support
- Safe bidirectional code synchronization

Success criterion:

The user can maintain two running instances, edit code locally or remotely, and transfer changes in either direction without losing work.

### Phase 3 — Persistent data and checkpoint management

Deliver:

- GCS integration
- Dataset caching and restoration
- Manual checkpoint upload
- Configurable periodic checkpoint upload
- Checkpoint restoration
- Experiment-specific storage layout

Success criterion:

A training experiment can save checkpoints to GCS, and a completely new instance can restore a checkpoint and resume execution.

## 13. Acceptance tests

The implementation is complete when the following scenarios work.

- [ ] Build the Docker image from the local computer.
- [ ] Publish and retrieve the same versioned image.
- [ ] Launch a compatible Vast.ai GPU through SkyPilot.
- [ ] Launch a GPU through Vast CLI.
- [ ] Connect using SSH and VS Code Remote SSH.
- [ ] Run an `in-hand-rotation` baseline smoke test.
- [ ] Launch two independent instances simultaneously.
- [ ] Modify code locally and synchronize it to an instance.
- [ ] Modify code remotely and synchronize it back locally.
- [ ] Detect conflicting local and remote modifications.
- [ ] Prevent accidental overwriting of unsynchronized changes.
- [ ] Restore datasets from GCS to local SSD.
- [ ] Upload checkpoints manually from the remote instance.
- [ ] Upload completed checkpoints periodically while training continues.
- [ ] Restore a checkpoint on a fresh instance.
- [ ] Disconnect SSH without terminating training.
- [ ] Manually stop and destroy an instance.
- [ ] Verify that required artifacts survive destruction of the original machine.

## 14. Design principles

1. **Disposable compute, persistent state.** No irreplaceable data should remain exclusively on a rented machine.
2. **Explicit operations.** Synchronization, provisioning, training, and destruction should be intentional commands.
3. **CLI-first.** Avoid requiring the Vast.ai web interface for routine operations.
4. **Remote-editing friendly.** Do not make automatic local-to-remote synchronization destroy remote edits.
5. **Multi-instance by design.** Development and training instances must be independent.
6. **Minimal complexity.** Prefer established CLIs and straightforward scripts over custom orchestration services.
7. **Reproducibility.** Environment versions, source revisions, configurations, and experiment metadata should be traceable.
8. **Failure visibility.** Upload failures, synchronization conflicts, and unsupported GPU configurations must be reported clearly.
9. **Manual lifecycle.** Do not add unnecessary automated shutdown, migration, or scheduling.
10. **Baseline first.** Prioritize a verified, functioning Isaac Gym training environment before implementing convenience features.

## 15. Guidance for the coding agent

You are responsible for researching and selecting the exact implementation details, including:

- Compatible Linux base image
- CUDA and NVIDIA runtime requirements
- Python, PyTorch, PyTorch3D, and Isaac Gym dependencies
- Dependency locking methodology
- Docker registry configuration
- SkyPilot/Vast integration details
- Cloud Storage authentication and transfer commands
- Bidirectional synchronization implementation
- CLI structure and argument design

Consult current official documentation and the baseline repository before selecting versions or writing configuration files.

Prefer to implement and validate the system in phases.

Do not replace the requested architecture with a different cloud provider, container orchestration platform, or storage system.

Do not migrate Isaac Gym to Isaac Lab as part of this infrastructure project.

Avoid modifying the research code unless required for compatibility, headless operation, or checkpoint management. Keep any such modifications minimal and documented.

Where credentials, an Isaac Gym distribution archive, or permission to rent a GPU are required, expose a clear setup step rather than hardcoding placeholders that appear to work.

The final deliverable should include working infrastructure files, a concise user-facing CLI guide, and documented results from the tests that could actually be executed.

### Reference documentation

- Baseline repository: [https://github.com/YingYuan0414/in-hand-rotation](https://github.com/YingYuan0414/in-hand-rotation)
- Baseline installation: [https://github.com/YingYuan0414/in-hand-rotation/blob/main/install.md](https://github.com/YingYuan0414/in-hand-rotation/blob/main/install.md)
- NVIDIA Isaac Gym: [https://developer.nvidia.com/isaac-gym/download](https://developer.nvidia.com/isaac-gym/download)
- SkyPilot: [https://docs.skypilot.ai/en/latest/](https://docs.skypilot.ai/en/latest/)
- SkyPilot Vast configuration: [https://docs.skypilot.ai/en/latest/reference/config.html](https://docs.skypilot.ai/en/latest/reference/config.html)
- Vast.ai CLI: [https://cloud.vast.ai/cli/](https://cloud.vast.ai/cli/)
- Google Cloud Storage CLI: [https://docs.cloud.google.com/sdk/gcloud/reference/storage/](https://docs.cloud.google.com/sdk/gcloud/reference/storage/)

