> Course final-project proposal, revised version of 2026-10-28, moved here from `NEW_PROPOSAL.md` and kept
> as written. It replaces the first version (moved from `DML_FINAL.md`), which stays in git history:
> `git show 52d4cf7:knowledge/project/Proposal.md`. What the revision changed for the plan:
> [[decisions/0004 Plan follows the revised proposal]]. Experiment IDs: [[experiments/Experiment Matrix]].
> Code-level plan: [[plans/Experiment Code Layout]].

# Distilling Spatial Vision for Visuotactile In-Hand Manipulation

## 1. Motivation, proposed approach, and hypotheses

### Motivation and problem statement

[Robot Synesthesia](https://arxiv.org/pdf/2312.01853) shows that a policy can learn dexterous in-hand manipulation from point clouds, tactile signals, and robot state without receiving privileged object state at deployment. Its point-cloud student combines camera points, points sampled from the robot hand, and points associated with active tactile sensors. This gives the policy useful spatial information, but deployment still requires a depth camera and alignment of the resulting point cloud with the robot.

Our project asks whether an RGB-based encoder can acquire enough of the point-cloud policy’s spatial understanding to remove the depth camera at deployment. We are also motivated by [Theia](https://rai-inst.com/wp-content/uploads/2024/12/Theia_Distilling-Diverse-Vision-Foundation-Models-for-Robot-Learning.pdf), which distills complementary visual knowledge from several foundation models into one encoder for robot learning. We will test whether this kind of visual pretraining makes it easier to transfer the task-specific knowledge of Robot Synesthesia’s PointNet policy into an RGB-based policy.

**The deployment policy will still receive tactile sensor activations**, along with robot state and task information. We do not require those activations to be projected into the RGB feature map or converted into 3D tactile points at deployment.

### Proposed approach

We separate the work into two stages:

1. **Visual pretraining:** Train a compact RGB encoder on images from the manipulation setting. Compare a reconstruction-based baseline with Theia-style distillation from DINOv2, then from combinations that add SAM and Depth Anything. These models supervise spatial image features. This stage does **not** use PointNet features, because the task-specific PointNet encoder has not yet been trained.

2. **Policy training and distillation:** Train or reproduce a depth-and-tactile PointNet policy following Robot Synesthesia. Use paired RGB, point-cloud, tactile, and robot observations to train an RGB-and-tactile policy. The RGB policy learns the depth policy’s actions; we also test whether matching an intermediate PointNet representation improves control. Only RGB images, tactile activations, and robot observations are available to the final policy.

The PointNet representation combines visual, robot, and spatial tactile information. Consequently, when matching that representation, the student predictor should receive **RGB, tactile activations, and robot state**. We should not require an RGB image alone to reproduce information that is only observable through touch.

### Main hypotheses

- A compact RGB encoder pretrained with spatial features from visual foundation models will support better manipulation than an encoder trained from scratch or solely for image reconstruction.
- Distilling from the depth policy’s intermediate representation, in addition to its actions, will help the RGB policy recover task-relevant spatial information.
- A single camera may suffice for some objects and hand configurations, especially with tactile feedback and observation history. A second view may help when object geometry or contact-relevant surfaces are persistently occluded.
- Raw tactile activations can remain useful without precisely projecting them into the camera’s feature map, although camera placement and the simulation-to-real gap will still matter.

## 2. Research questions

1. **What does visual pretraining contribute?** Do DINOv2, SAM, and Depth Anything provide complementary information for this manipulation task, and which combination improves downstream control?
2. **Can task-specific 3D knowledge transfer to RGB?** Does matching the depth policy’s intermediate representation improve an RGB policy beyond action imitation alone?
3. **How much geometry can the deployed inputs reveal?** Where does one RGB view plus tactile and robot state suffice, and where does a second view help?
4. **How should touch enter the RGB policy?** Is retaining tactile activations as ordinary policy inputs sufficient for useful visuotactile control?
5. **What limits performance?** When the RGB policy falls short of the depth policy, is the likely cause encoder capacity, insufficient training, occlusion, or information unavailable from its inputs?

## 3. Experiments, boundaries, and expected results

### 3.1 Visual pretraining and distillation

We will train the **same RGB encoder architecture** with several initialization or pretraining recipes:

| Condition | What it tests |
|---|---|
| Training from scratch | Baseline for the value of visual pretraining |
| Reconstruction-based pretraining, such as a VAE encoder | Whether learning to retain image appearance helps control |
| DINOv2 feature distillation | Whether general spatial and object features help |
| DINOv2 + SAM feature distillation | Whether adding object-boundary and region information helps |
| DINOv2 + SAM + Depth Anything feature distillation | Whether adding depth-related supervision helps further |

These experiments train the **vision encoder**, not the manipulation policy. They cannot by themselves establish that the encoder has learned Robot Synesthesia’s task-specific PointNet representation. We will first inspect held-out spatial probes, such as object position or relative hand–object geometry in simulation, and then compare the encoders under the same downstream policy-training procedure.

We expect spatial pretraining to help relative to training from scratch, but do not assume that adding each teacher will improve results. SAM or Depth Anything features could add useful cues, prove redundant, or transfer poorly to rendered manipulation images. The policy results, rather than visual feature-matching scores alone, will determine whether a teacher is useful.

### 3.2 Policy training and distillation

We will first establish the depth-and-tactile PointNet policy as the **task-specific reference**. The principal RGB-policy comparison will then hold its observations, training data, policy head, and evaluation conditions fixed while changing the visual encoder or distillation target.

| Experiment | What it does | Boundary and expected insight |
|---|---|---|
| Depth-and-tactile PointNet reference | Reproduce or train the Robot Synesthesia-style student | Establishes a reachable depth-policy benchmark; it does not answer whether RGB can replace depth |
| RGB action imitation | Train the RGB-and-tactile policy to match depth-policy actions | Tests whether behavior transfers without intermediate feature matching |
| RGB action + PointNet feature distillation | Also train the student’s fused RGB-and-tactile representation toward the PointNet representation | Tests whether transferring the learned 3D-rich feature provides an additional benefit |
| Tactile and camera-view ablations | Compare RGB with and without tactile input, then one versus two RGB views | Tests which observations resolve failures; it does not isolate pretraining effects unless the encoder is fixed |
| Encoder size check | Repeat the strongest recipe with a larger RGB encoder | Helps distinguish a capacity limit from an input-information limit |

Primary outcomes will be manipulation success, achieved rotation, object drops, and the gap relative to the depth policy on held-out objects. We will also inspect failures by object shape, occlusion, and camera position. A negative result is informative: if a larger encoder cannot close the gap but a second camera can, visibility is a stronger explanation than model size.

## 4. Detailed experiment settings for development

### 4.1 Visual pretraining and distillation

**Data.** Collect synchronized RGB frames from the manipulation simulator across training objects, hand configurations, contacts, and camera viewpoints. Reserve separate object identities for testing so that an encoder cannot succeed merely by recognizing shapes seen during training. Use the same image collection for every pretraining condition.

**Encoder.** Start with a DeiT/ViT-Tiny RGB backbone at roughly **5–6 million parameters**, using 224 × 224 images and 16 × 16 patches. Keep its spatial patch tokens during pretraining. For each foundation-model teacher, attach a small training-only feature translator that maps the student’s patch features to that teacher’s feature format. This follows Theia’s basic design: separate translators supervise one shared encoder, and only the encoder is needed downstream. Theia also reports that spatial tokens are more useful than a single global token for its downstream robot tasks. [Theia method](https://rai-inst.com/wp-content/uploads/2024/12/Theia_Distilling-Diverse-Vision-Foundation-Models-for-Robot-Learning.pdf); [DeiT sizes](https://github.com/facebookresearch/deit/blob/main/README_deit.md).

For the policy, compress the spatial features into a **256-dimensional visual vector**. Retain the full spatial features until this point so that pretraining can teach local geometry rather than only a global image summary.

**Comparison procedure.** Keep encoder architecture, training images, and downstream policy procedure fixed across teacher combinations. Precompute foundation-model features where practical. This is particularly useful for SAM and Depth Anything: Theia cached teacher features because loading and running its large teachers during every student update was expensive. [Theia training details](https://rai-inst.com/wp-content/uploads/2024/12/Theia_Distilling-Diverse-Vision-Foundation-Models-for-Robot-Learning.pdf).

**Scope decision.** Begin with one fixed RGB camera and the scratch, reconstruction, and DINOv2 conditions. Add SAM and Depth Anything sequentially once the first policy comparison works. This keeps the project answerable even if extracting every teacher feature proves costly.

### 4.2 Policy training and distillation

**Reference policy.** Robot Synesthesia’s released small PointNet applies a `6 → 64 → 256` pointwise MLP followed by max pooling, producing a **256-dimensional** vector. Its released policy configuration uses a **512 → 256 → 256** MLP after concatenating that vector with nonvisual observations. The PointNet itself has only about **17,000 parameters**; its low parameter count reflects the fact that it starts with explicit 3D points. The paper’s combined input contains up to 512 camera points, 168 sampled hand points, and 128 tactile points. [PointNet implementation](https://github.com/YingYuan0414/in-hand-rotation/blob/main/rl_games/algos_torch/pointnets.py); [policy configuration](https://github.com/YingYuan0414/in-hand-rotation/blob/main/isaacgymenvs/cfg/train/AllegroArmMOARPPO.yaml); [paper](https://arxiv.org/pdf/2312.01853).

**RGB policy.** Use the pretrained RGB encoder to produce a 256-dimensional visual vector. Combine it with tactile activations and robot observations through a small fusion module that outputs a **256-dimensional fused vector**. Concatenate this vector with the same nonvisual policy observations used by the depth reference, then use the same **512 → 256 → 256** action MLP. The duplicated access to tactile and robot observations mirrors the reference policy, which receives binary tactile readings as ordinary observations as well as spatial tactile points in PointNet.

The fusion module gives us a sensible target for intermediate distillation: its output can match the PointNet vector because both sides have access to information about touch and the hand. Keep the fusion module and action head identical across all RGB pretraining comparisons.

**Training sequence.**

1. Train or load the privileged-state teacher and the depth-and-tactile PointNet student using the Robot Synesthesia setup.
2. Collect paired observations and action labels from the fixed depth policy.
3. Train each RGB-and-tactile policy with behavior cloning. Compare action imitation alone against action imitation plus intermediate PointNet feature matching.
4. If the simulator and time permit, use DAgger-style data collection to correct failures encountered by the RGB policy. Apply the same procedure to every compared RGB model.

Robot Synesthesia itself uses behavior cloning followed by DAgger for its point-cloud student, providing a useful starting procedure rather than a requirement that every part be reproduced at full scale. [Robot Synesthesia training pipeline](https://arxiv.org/pdf/2312.01853).

**Evaluation.** Test on held-out object identities and several seeds under identical initial states. Report results for one RGB view, two RGB views if available, and the depth reference. In the two-view model, share the RGB encoder between cameras and fuse the view features back to a single 256-dimensional vector; this keeps the policy head fixed. Add controlled camera-position perturbations to test robustness. The RGB policy does not need precise camera-to-tactile projection, but it may still depend on a consistent camera setup.

**Capacity and resources.** Start with ViT-Tiny and run one targeted ViT-Small comparison, approximately **22 million parameters**, if the first RGB policy underperforms. Keep the 256-dimensional policy interface and action head fixed so the comparison concerns encoder capacity. Plan for a GPU capable of training the compact encoder and policy, storage for paired simulation observations and cached teacher features, and additional GPU memory or smaller teacher variants when extracting SAM and Depth Anything features. Theia’s approximately 152 H100 GPU-hours describe broad ImageNet-scale distillation; our task-specific image collection should be smaller, but its extraction and storage costs still need to be measured rather than assumed. [Theia resource report](https://rai-inst.com/wp-content/uploads/2024/12/Theia_Distilling-Diverse-Vision-Foundation-Models-for-Robot-Learning.pdf).
