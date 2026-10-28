> Submitted course project proposal, moved here from `DML_FINAL.md` on 2026-10-28 and kept as written.
> Decisions made since then live in [[decisions/0002 Axis rotation as the primary task]] and other notes under `decisions/`;
> the code-level plan is [[plans/Experiment Code Layout]].

# Distilling Spatial Vision for Visuotactile In-Hand Manipulation

## 1. Motivation, proposed approach, and hypotheses

[Robot Synesthesia](https://arxiv.org/abs/2312.01853) combines a depth-camera point cloud, robot geometry, and tactile contacts in a shared 3D space for in-hand manipulation. This gives its policy an explicit view of where the object and active contacts are relative to the hand, but requires depth sensing and alignment between the camera and robot. Our project asks whether a policy can retain much of that spatial reasoning using ordinary RGB images at deployment. Tactile sensor activations will remain available, but the deployed policy will process them through a separate branch rather than placing them into the visual representation as 3D points.

We are motivated by [Theia](https://proceedings.mlr.press/v270/shang25a.html), which distills knowledge from several vision foundation models into one image encoder for robot learning. We propose to extend this idea with a task-specific geometric teacher: alongside models such as DINOv2 and Depth Anything, a point-cloud encoder trained on the hand–object scene can guide an RGB encoder toward spatial features useful for manipulation. The resulting image encoder will be used by an RGB-and-tactile policy. A depth-based Robot Synesthesia policy will provide a reference for policy training and evaluation.

We hypothesize that geometric distillation will improve an RGB policy over using generic visual features alone, particularly when object–finger relationships are difficult to judge from appearance. A second RGB view may help when the hand occludes the object, although one view may suffice in a fixed robot setup. We also hypothesize that separate tactile input can retain some of the benefit of touch without requiring explicit camera-to-tactile point alignment at deployment. Whether this reduces sensitivity to camera placement is an experimental question.

## 2. Research questions

1. **Spatial perception:** Can an RGB encoder learn object–hand geometry useful for manipulation when depth is available only during training?
2. **Value of the teachers:** Does supervision from a task-specific point-cloud encoder improve on DINOv2 features and depth-related supervision?
3. **Tactile fusion:** How much performance changes when tactile activations are supplied as a vector rather than as spatial points? This must be measured separately from the effect of removing depth.
4. **Policy transfer:** Can an RGB-and-tactile policy recover the behavior of a depth-based, spatially fused visuotactile policy?
5. **Views and camera placement:** When does a second RGB view help, and how well does the policy tolerate camera viewpoints different from those used in training?

## 3. Experiments, boundaries, and expected results

### 3.1 Visual pretraining and distillation experiments

**V0 — Pretrained visual features.** Use a pretrained DINOv2 encoder without task-specific geometric distillation. This establishes what a strong general-purpose image representation already provides. It does not establish that its features contain accurate metric depth or the particular object–finger geometry needed by the policy. We expect it to be a meaningful baseline, but to leave room for improvement in ambiguous or occluded scenes.

**V1 — Multiple visual and depth teachers.** Train one RGB encoder using DINOv2 features, depth-related features from Depth Anything, and valid measured depth from paired RGB–depth training observations. Separate lightweight output heads will let the shared encoder learn from these different targets; only the shared encoder will be needed by the policy. Compare V1 with V0, and use smaller teacher ablations if needed to determine which targets contribute. We expect better held-out depth and spatial probes than V0. Better geometry may not automatically improve manipulation if visual geometry is not the policy’s limiting factor.

**V2 — Add a point-cloud teacher.** Train a depth-only PointNet-like encoder on the same hand–object scenes, then add its geometric features as targets for the RGB encoder. A pooled scene feature provides a simple first target. If useful local point features are available, pair visible 3D points with the RGB patches from which they were generated and distill those features as well. Comparing V2 with V1 isolates the added value of the point-cloud teacher. It does not, by itself, show that the full visuotactile policy has been transferred. We expect the greatest potential benefit on held-out object shapes and difficult object–finger configurations; a null result would also be informative.

All visual probes will use held-out objects or trajectories. We will assess geometry near the object and hand rather than treating feature-matching accuracy alone as evidence of useful spatial perception.

### 3.2 Policy training and distillation experiments

**P0 — Spatially fused depth reference.** Reproduce or adapt the Robot Synesthesia policy that receives depth-camera points, robot points, tactile points, and robot state. This is the main reference for manipulation performance. It does not test RGB-only visual deployment.

**P1 — Depth with separate tactile input.** Retain depth, but provide tactile activations through a separate branch. Comparing P1 with P0 estimates the cost of changing tactile fusion while keeping depth available. We expect similar performance on some situations, with a possible gap where explicit contact location is especially helpful.

**P2 — RGB with separate tactile input.** Replace the depth visual input in P1 with each visual encoder from V0–V2. Keep tactile activations, robot state, training actions, and the policy head as comparable as possible. Comparing P2 with P1 examines the effect of replacing depth; comparing its V0, V1, and V2 versions examines the value of visual pretraining. We expect geometry-trained encoders to help most on unfamiliar shapes and visually ambiguous states.

**P3 — Distill the fused policy representation.** Starting from the best P2 configuration, additionally train the *combined* RGB, tactile, and robot-state representation to resemble the fused representation of P0. This target is applied after tactile input enters the student, because P0’s fused feature depends on touch. Keep action supervision the same as in P2 so the comparison isolates this additional feature target. We expect it may close part of the gap to P0; failure to help would suggest that directly matching P0’s latent feature is unnecessary or too difficult across the two input formats.

**P4 — Two views and camera robustness.** Repeat the strongest RGB policy with a second camera view, concentrating evaluation on hand occlusion. Then test one- and two-view policies on genuinely changed camera viewpoints, both with and without viewpoint variation during training. We expect two views to help selectively rather than uniformly. We do not expect robustness to arbitrary camera placement: avoiding an explicit camera-to-tactile transform at runtime does not guarantee viewpoint invariance.

Primary policy outcomes will be rotation achieved, object drops or time to fall, and performance on held-out objects. We will also record inference time so any gain from a second view can be weighed against its added cost.

## 4. Detailed experiment settings for development

### 4.1 Visual pretraining and distillation settings

We will start from one in-hand rotation task in the released [Robot Synesthesia codebase](https://github.com/YingYuan0414/in-hand-rotation). A short pilot will establish that we can render synchronized RGB and depth and obtain a stable depth-based reference policy. The main dataset will contain RGB frames, matching depth, camera metadata, robot joint state, tactile activations, object state available in simulation, and actions. We will assign complete trajectories and objects to training or evaluation before computing teacher features, rather than splitting adjacent frames across sets.

The visual student will be a compact image encoder producing a grid of spatial features. DINOv2 and Depth Anything will be run as frozen teachers, with their outputs computed and stored ahead of student training where practical. Depth Anything may also serve as an initialization or a standalone depth baseline. Measured simulation depth will remain the primary metric-depth target when available. We will distinguish relative from metric depth outputs when selecting checkpoints.

For the point-cloud teacher, we will initially use only depth-derived camera points. This keeps its feature targets visual: tactile points will not be included in a target that the RGB encoder must match on its own. The 3D encoder can be trained on simulation geometry targets such as object pose, then frozen. If local feature distillation is attempted, each sampled camera point will retain its source pixel so its feature can supervise the corresponding RGB patch; points without valid visible correspondence will be excluded. We will first test a pooled 3D feature target and add local matching only if the simpler experiment leaves a clear question unanswered.

Initial development will use one RGB view and a small pilot dataset to check synchronization, feature shapes, and training stability. We will then enlarge the dataset based on held-out learning curves. For the two-view experiment, the same image encoder will process each view, followed by a view-fusion module. Data and object splits will remain fixed. Alignment needed to prepare training targets may use depth and camera calibration; the deployed RGB encoder will not receive depth.

### 4.2 Policy training and distillation settings

The original method first trains a privileged-state RL policy and uses its trajectories to train a depth-based visuotactile policy. We will reuse available code or checkpoints where feasible. If the privileged policy must be retrained, that cost will be assessed before expanding beyond the first rotation task. P0 and P1 will be established before training the RGB policies, so we can distinguish the effects of tactile fusion and depth removal.

Each policy will receive the same nonvisual information: tactile sensor activations, robot joint state, rotation goal, and the relevant recent state or command history. P0 will additionally receive its spatialized tactile and robot points; P1 will receive depth with tactile activations in a separate branch; P2 and P3 will receive RGB features instead of depth. We will use the same action representation, controller, demonstration trajectories, and evaluation episodes across comparisons. The RGB policy will initially train with its visual encoder frozen, followed by a separate fine-tuning comparison. P3 will add the fused-feature target while retaining P2’s action targets.

We will evaluate on objects and trajectories absent from visual and policy training. Once the pipeline is stable, we will use repeated training runs and a fixed set of evaluation episodes for each condition, reporting variation rather than relying on one run. Occlusion will be analyzed explicitly, and camera robustness will be tested by moving the rendered or physical viewpoint—not merely by changing a calibration value that the RGB policy never reads. A later real-robot test is contingent on hardware access and adequate simulation results.

The core experiments should be feasible with one GPU of roughly 24 GB by running large teachers separately and caching their outputs. A second or larger-memory GPU would speed simulation and two-view experiments. We will prioritize the depth reference, separate-tactile control, and V0–V2 RGB comparisons; policy feature distillation, two views, and broader camera-robustness tests follow once those comparisons work reliably.
