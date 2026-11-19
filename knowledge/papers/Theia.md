# Theia: Distilling Diverse Vision Foundation Models for Robot Learning

Shang et al., CoRL 2024 ([paper](https://rai-inst.com/wp-content/uploads/2024/12/Theia_Distilling-Diverse-Vision-Foundation-Models-for-Robot-Learning.pdf),
[code](https://github.com/rai-opensource/theia)). The template for our encoder pretraining
([[project/Paper Plan]] §2.5). First port: [[experiments/Encoder pilot (DINOv2 and CLIP)]].

## What it does

One compact student (DeiT-Tiny/Small/Base) is trained to predict the spatial features of several
frozen vision foundation models at once. A small training-only "translator" head per teacher maps the
student's patch tokens to that teacher's feature map; only the student encoder is kept for robot
learning. Spatial tokens transfer better than a single global token in their downstream tests.

## Implementation facts (read from the code, commit `a63701c`)

Default config: `src/theia/configs/train_rvfm_imagenet.yaml` and its groups.

- **Student:** Hugging Face `ViTModel` built from the `facebook/deit-*-patch16-224` config with
  **random weights** (`pretrained: False`; `models/backbones.py` `DeiT`). The default backbone is
  DeiT-Small; the README's training example uses DeiT-Tiny. It keeps the [CLS] token; translators drop it.
- **Teachers** (`configs/training/target_models/*.yaml`, `foundation_models/common.py`):
  - `facebook/dinov2-large`: `Dinov2Model.last_hidden_state` (after the final LayerNorm), 16×16×1024;
  - `openai/clip-vit-large-patch14`: `CLIPVisionModel.last_hidden_state` (before the post-LayerNorm),
    16×16×1024;
  - `google/vit-huge-patch14-224-in21k` (16×16×1280), `facebook/sam-vit-huge` (64×64×256), and
    `LiheYoung/depth-anything-large-hf` (head features resized to 64×64×32).
  - The default mix `cdiv` is CLIP + DINOv2 + ViT-H; the released `cddsv` adds Depth Anything and SAM.
- **Teacher inputs:** images resized to 224×224, then each model's own Hugging Face processor. DINOv2's
  processor resizes to 256 and center-crops 224, CLIP's does not crop, and the student's DeiT processor
  crops like DINOv2, so CLIP's token grid is not aligned with the student's.
- **Feature storage:** precomputed once, stored per image as bfloat16 safetensors in webdataset shards.
- **Target normalization** (`dataset.feature_norm: True`): per-channel mean and std over all tokens of the
  training set (`scripts/preprocessing/calc_feature_mean.py`; the file named `var` holds the std).
- **Translator** `lconv` (`models/adapter_heads.py` `LightConvAdapterHead`), hidden size = student width:
  - 14×14 → 16×16 with a 3×3 transposed conv;
  - LayerNorm over the whole (C, H, W) map, 3×3 conv, ReLU, LayerNorm, 3×3 conv, ReLU, LayerNorm;
  - a per-token linear to the teacher's channels.
- **Loss** (`models/rvfm.py`, `scripts/train/train_rvfm.py`): per teacher, cosine loss on the whole
  flattened feature map, smooth L1 (beta 1) and MSE; teachers weighted equally; main loss
  `0.9 · cos + 0.1 · smooth-L1`.
- **Optimization** (`configs/training/frame_level.yaml`):
  - AdamW, betas (0.9, 0.999), weight decay 0.01, none on biases and 1-D parameters;
  - lr = 2e-3 × total batch / 512 (64 per GPU × 8 GPUs);
  - linear warmup over the first 10% of steps from 1% of the lr, then **constant** (the cosine
    schedule exists but is not the default);
  - 50 epochs over ImageNet-1k, no gradient clipping, **no image augmentation**.

## How we differ (encoder pilot, and the planned encoders)

- **Images** come from our simulator (`datasets/axis-x-img-pilot`), not ImageNet. The translators and
  loss are ported exactly.
- **Inputs:** every model gets the same 224×224 render with only its own mean/std normalization, so all
  token grids are aligned.
- **Storage:** features are stored as float16 `.npy` shards.
- **Our ViT** is written out (`dml/encoders/vit.py`) to stay free of transformers in the Python 3.8
  image. LayerNorm eps is 1e-6 rather than Hugging Face's 1e-12.
- **Training precision:** mixed bfloat16 instead of float32.
