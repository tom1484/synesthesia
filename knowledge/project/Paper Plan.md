# Paper plan: distilling a depth policy's 3D understanding into an RGB policy

> Status: **approved by the user on 2026-11-19.** This is what the project will present at the end,
> written as a paper with the results left blank. Every plan, config and run serves a table or figure
> here. It replaced the course proposal, which stays in git history
> ([[decisions/0009 Plan follows the paper plan]]). Agents change it only with the user's approval.
> How each step is run, and its status: [[experiments/Experiment Plan]].

Working title: **Seeing Depth Without a Depth Camera: Distilling 3D Understanding into an RGB
Visuotactile Policy for In-Hand Rotation**

## Abstract (planned)

Robot Synesthesia showed that a robot hand can rotate objects in its fingers using a point cloud from a
depth camera together with touch sensing. We ask whether an ordinary color (RGB) camera can replace
the depth camera. We train an RGB-and-touch policy by distillation from two sources. First, its image
encoder is pretrained to reproduce the features of large vision models: DINOv2 alone, or DINOv2 together
with the monocular depth model Depth Anything. Second, the policy imitates the depth policy, either
its actions alone or its actions together with its internal 3D summary of the scene. On objects held
out from training, the best RGB policy reaches **[__]%** of the depth policy's rotation. Copying the 3D
summary adds **[__]** over imitating actions alone, and the gain is **[larger / smaller]** when the
encoder was pretrained with depth-aware features. **[One sentence on frozen vs fine-tuned encoders,
camera shifts and encoder size.]**

## 1. Introduction

- **Problem.** Point-cloud policies need a depth camera calibrated to the robot. RGB cameras are
  cheaper and more common, but an image does not directly give the 3D geometry that in-hand
  manipulation depends on.
- **Idea.** Transfer 3D understanding into the RGB policy from two directions:
  - **from general vision models**, by pretraining the image encoder to copy their features (Theia's
    recipe);
  - **from the task-specific depth policy**, by training the RGB policy to reproduce the depth policy's
    internal 3D summary as well as its actions.
- **Questions:**
  1. Can an RGB-and-touch policy match the depth-and-touch policy?
  2. How much does each kind of distillation contribute, and do the two combine?
  3. Should the pretrained encoder be frozen or fine-tuned while learning the policy?
  4. How sensitive is the RGB policy to the camera's position, and to the encoder's size?
- **Planned contributions:** a controlled comparison of these distillation sources under one task,
  dataset and policy network, and an analysis of whether matching the 3D summary actually makes the
  RGB policy's internal state carry 3D information about the object.

## 2. Method

### 2.1 Task

- An Allegro hand on an arm, simulated in Isaac Gym, keeps rotating an object about the x axis.
- 16 object shapes in 4 families. **4 shapes are held out**, one per family
  ([[decisions/0008 Hold out one shape per family]]). No policy that we compare is trained on them.
- The policies receive at every step:
  - the camera view (depth policy: a point cloud; RGB policy: a color image);
  - the 16 touch sensors (on or off);
  - the hand's joint readings and the task information, as in Robot Synesthesia.

### 2.2 Expert (simulator-only)

- Trained by reinforcement learning (PPO) with exact object pose and contact information, which only a
  simulator provides. It is not a compared method: it only demonstrates the task for the depth policy.
- Fix before use: our first expert fails after about two turns, because the orientation input
  returns to its start value then. As in Robot Synesthesia's teacher input list, the retrained expert
  does not see the object's orientation ([[decisions/0012 Expert does not see the object's orientation]]).

### 2.3 Depth-and-touch policy (the reference)

- Robot Synesthesia's student policy, rebuilt.
- **Input point cloud:** up to 512 points from the depth camera, 168 points sampled on the hand, and up
  to 128 points where touch sensors fire.
- **3D summary:** a small PointNet (each point's 6 numbers → 64 → 256, then the maximum over points)
  gives a **256-number summary of the scene**.
- **Action network:** the summary, joined with the touch and joint readings, goes through a 512 → 256
  → 256 network that outputs the action.
- **Training:** imitates the expert's actions on the 12 training shapes.

### 2.4 RGB-and-touch policy

- **Camera:** one 224 × 224 color image from **the same fixed camera position as the depth camera**.
  The hand, arm and objects have fixed, realistic colors (upstream randomizes them per simulation).
- **Image encoder:** a small vision transformer (ViT-Tiny, 5.5 M parameters, 16 × 16 pixel patches).
  Its patch features are compressed to 256 numbers.
- **Fusion module:** combines those 256 numbers with the touch and joint readings into a **256-number
  fused vector**. It is the same size as the depth policy's 3D summary, so the two can be compared
  directly. It also receives touch, because the depth policy's summary contains touch points that an
  image alone does not show.
- **Action network:** identical to the depth policy's: the fused vector, joined with the touch and joint
  readings, goes through 512 → 256 → 256.

### 2.5 Distillation source 1: pretraining the encoder on vision models

- The encoder learns to reproduce, patch by patch, the features of large vision models on images of
  this scene, as in Theia. Each vision model gets its own small head ("translator") that exists only
  during pretraining.
- **Encoders compared:**

| Encoder | Pretraining | What it adds |
| --- | --- | --- |
| No pretraining | none; the encoder learns only during policy training | control |
| DINOv2 | copies DINOv2 (large) | general object and spatial features |
| DINOv2 + Depth Anything | copies DINOv2 and Depth Anything V2 (large) | adds features from a model trained to estimate depth from one image |

- **Pretraining images:** recorded with the expert driving, on the 12 training shapes. Half come from the
  policy camera's position and half from random viewpoints around the hand. Held-out shapes are used
  only to check the encoder.

### 2.6 Distillation source 2: imitating the depth policy

The RGB policy learns from data in which the depth policy drives, using one of two training targets:

| Target | Loss | What it tests |
| --- | --- | --- |
| **Actions** | match the depth policy's action | whether behavior transfers through actions alone |
| **Actions + 3D summary** | the same, plus pull the RGB policy's fused vector toward the depth policy's 256-number 3D summary at the same moment | whether copying the internal 3D representation transfers 3D understanding and improves control |

- **Summary loss:** cosine distance, plus a small weight on the squared error. Its weight relative to
  the action loss is chosen on one encoder with a short sweep on the training shapes, then fixed for
  every run.

## 3. Experimental setup

### 3.1 Data

| Dataset | Who drives | Recorded each step | Shapes | Used for |
| --- | --- | --- | --- | --- |
| Expert demonstrations | the expert | point cloud, touch, joints, expert action | 12 training | training the depth policy |
| Pretraining images | the expert | RGB images (policy camera + random viewpoints) and the vision models' features | 12 training (+ 4 held-out for encoder checks) | pretraining encoders |
| Paired data | the depth policy | RGB image, point cloud, touch, joints, the depth policy's action and 3D summary | 12 training | training every RGB policy |

- **Sizes:** set after measuring recording speed and bytes per step (targets: about 100,000
  pretraining images, and as many paired steps as the budget allows). The pretraining pilot plateaued
  at 18,000 images, so more images matter more than longer training.

### 3.2 Evaluation

- **Protocol:** Robot Synesthesia's. 500 episodes of up to 50 seconds each, from fixed starting states,
  on the **4 held-out shapes** (main result) and the 12 training shapes (to measure the drop on new
  shapes).
- **Metrics:**
  - **Turns per episode:** total rotation achieved. This is the main metric.
  - **Survival time:** seconds before the episode ends.
  - **Success rate:** the share of episodes that last the full 50 s without the object tilting off
    its axis, drifting away or falling.
  - **How episodes end:** tilt, drift, drop or time limit.
  - **The paper's reward per episode,** for comparison with Robot Synesthesia.
- **Relative score:** an RGB policy's turns as a percentage of the depth policy's, on the same shapes.
- **Seeds:** 3 policy-training seeds for the main grid, reported as mean ± standard deviation. 1 seed
  for the secondary experiments.

### 3.3 Representation analysis

To tell whether matching the 3D summary transfers 3D understanding rather than only shaping
behavior:

- **Agreement:** cosine similarity between the RGB policy's fused vector and the depth policy's 3D
  summary on held-out shapes. This is measured for both targets, so the actions-only policies show how
  much agreement arises without asking for it.
- **3D probe:** a linear model reads each policy's fused vector and predicts the object's position,
  orientation and position relative to the fingertips. A better probe on held-out shapes means more 3D
  information in the policy's internal state.

## 4. Experiments

### Experiment 1: Can an RGB policy match the depth policy?

- **Compared:** the expert, the depth policy, and the best RGB policy from Experiment 2.
- **Table 1:** turns, survival time, success rate and the paper's reward, on held-out and training
  shapes.
- **Expected:** the RGB policy reaches a large share of the depth policy's turns on training shapes,
  with a wider gap on held-out shapes, where geometry can't be memorized. A result at or near 100% on
  held-out shapes supports replacing the depth camera.

### Experiment 2: What does each kind of distillation contribute?

- **Grid:** 3 encoders (no pretraining, DINOv2, DINOv2 + Depth Anything) × 2 targets (actions; actions
  + 3D summary). That gives 6 policies, each trained with 3 seeds, all fine-tuned end to end.
- **Figure 2:** turns on held-out shapes for all 6 cells.
- **Figure 3:** the representation analysis (agreement and 3D probe) against turns.
- **What to read off:**
  - **Vision-model pretraining:** do DINOv2 and DINOv2 + Depth Anything beat no pretraining?
  - **3D-summary target:** does adding it beat actions alone, for each encoder?
  - **Interaction:** does the 3D-summary target help more when the encoder already has depth-aware
    features (DINOv2 + Depth Anything), or less, because they overlap?
- **Expected:** both sources help. The 3D-summary target raises the agreement and the 3D probe, and
  the gain in turns follows the gain in the probe. If turns improve without the probe, the summary
  shapes behavior rather than adding 3D information.

### Experiment 3: Frozen or fine-tuned encoder?

- **Added cells:**
  - the DINOv2 and DINOv2 + Depth Anything encoders **frozen**, under both targets (4 policies);
  - a **frozen random encoder** under both targets (2 policies), the frozen counterpart of no
    pretraining.
- **Table 3:** frozen against fine-tuned, on held-out and training shapes.
- **What it can show:**
  - **Whether the vision models' features already hold what control needs.** If frozen is close to
    fine-tuned, pretraining did the work. If frozen is far behind, the encoder must adapt to the task.
  - **Whether fine-tuning costs generalization.** Fine-tuning on 12 shapes may raise training-shape
    scores but lower held-out ones by overwriting general features. A frozen encoder that wins on
    held-out shapes would show this.
  - **Where the 3D summary is learned.** With a frozen encoder, the summary loss trains only the fusion
    module. If the 3D-summary target still helps when frozen, the 3D information was already present
    in the pretrained features and only needed to be read out. If it helps only when fine-tuned, the
    3D knowledge is being written into the encoder.
  - **How much of no pretraining's score comes from training the encoder at all,** against a fixed
    random projection.

### Experiment 4: Sensitivity to the camera's position

- **Setup:** evaluate the Experiment 2 policies (and the depth policy) with the camera moved at
  evaluation time only, by 1, 2 and 4 cm and by 2, 5 and 10 degrees around its trained pose.
- **Figure 4:** turns against the size of the shift.
- **Expected:** all policies degrade. Encoders pretrained on random viewpoints may degrade more slowly.
  The depth policy is shifted the same way, which shows whether RGB policies are more fragile.

### Experiment 5: A larger encoder

- **Setup:** repeat the best recipe with ViT-Small (22 M parameters) instead of ViT-Tiny, under both
  targets, with 1 seed.
- **What it tells:** if the larger encoder narrows the gap to the depth policy, capacity was limiting.
  If not, the missing piece is information the image doesn't provide.

## 5. Limitations (planned)

- Simulation only, with realistic but fixed colors. No real-robot test, and no lighting or texture
  variation.
- One task (rotation about x), one object set and one camera.
- Students learn only by imitation. There are no correction rounds in which the RGB policy drives and
  the depth policy labels (Robot Synesthesia used them for its student).
- 3 seeds for the main grid and 1 for secondary experiments.

## Appendix A: Names used in notes, configs and runs

Plain words replace the old letters (R, D, V, P). Every name says what the thing is. Old labels, which
stay in earlier run IDs and dataset names, map to these in [[decisions/0009 Plan follows the paper plan]].

| Thing | Name |
| --- | --- |
| Expert | `expert-v2` (the retrained one used from now on); earlier: `expert-v1`, `expert-smoke` |
| Depth policy | `depth-policy` |
| Encoders | `enc-none`, `enc-random-frozen`, `enc-dino`, `enc-dino-da`, `enc-dino-da-vits` (ViT-Small) |
| Targets | `act` (actions), `act-3d` (actions + 3D summary) |
| RGB policies | `rgb_<encoder>_<target>[_frozen]`, for example `rgb_dino-da_act-3d` or `rgb_dino_act_frozen` |
| Datasets | `expert-demos`, `pretrain-images`, `paired-data` |
| Experiments | `rgb-vs-depth` (1), `distillation-grid` (2), `frozen-vs-tuned` (3), `camera-shift` (4), `encoder-size` (5) |
| Run names | `<stage>_<thing>_s<seed>[_<variant>]`, or `_w<worker>` for recording workers, for example `train_rgb_dino_act-3d_s1`, `eval_rgb_dino_act-3d_s1_shift-2cm`, `collect_paired-data_w0`, `extract_pretrain-images_dinov2`. The run ID adds the date and time in front |

## Appendix B: Compute plan (10 days, under $50)

Estimates, to be replaced by measurements in the setup phase. RTX 3090 at about $0.26/hr; RTX 3060
at about $0.09/hr.

| Item | Runs | Estimate |
| --- | --- | --- |
| Expert retrain | 1 | ≤ 33 h on a 3090, ≤ $8.50 (less if the compute check finds headroom) |
| Recording: demonstrations, pretraining images, paired data | 3 | to be measured; image rendering at 224 × 224 is the unknown |
| Vision-model features (DINOv2, Depth Anything) | 1 | about 1 h per 100,000 images per model on a 3090 (pilot: 40 images/s per model on a 3060) |
| Encoder pretraining (DINOv2; DINOv2 + Depth Anything; ViT-Small) | 3 | 2–4 h each |
| Depth policy | 1 (+ evaluation) | a few hours |
| RGB policies: Experiment 2 (18), Experiment 3 (6), Experiment 5 (2) | 26 | the largest item; set by measured training and evaluation speed |
| Camera-shift evaluations | 7 policies × 6 shifts | evaluation only |

If measurements exceed the budget, cut in this order: Experiment 5; then Experiment 3's frozen random
encoder; then the training-shape evaluations; then 2 seeds instead of 3 in Experiment 2.
