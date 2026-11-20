# 0014 Depth Anything features pooled to the patch grid

Date: 2026-11-20. Status: accepted by the agent. Code: `dml/teachers/depth_anything.py`,
`dml/cfg/teachers/dinov2_da.yaml`.

## Decision

`enc-dino-da` copies Depth Anything V2 Large (`depth-anything/Depth-Anything-V2-Large-hf`) through its
depth head's last hidden features (`head.activation1`, after `conv2`: 32 channels at the input
resolution), averaged over each 14 × 14 pixel block into a 16 × 16 × 32 grid aligned with DINOv2's
tokens. The model sees the same 224 × 224 image with its own mean and std, no resize to 518.

## Why

- Theia distills Depth Anything through these head features (it keeps them at 64 × 64); they carry the
  depth-specific information.
- Our translators map to square grids of the student's size only (`dml/encoders/translators.py`), so
  the map is pooled to the patch grid rather than kept at 64 × 64.

## Alternatives rejected

- **The backbone's last hidden state (16 × 16 × 1024):** Depth Anything's backbone is a fine-tuned DINOv2,
  so it would largely repeat the DINOv2 target.
- **64 × 64 targets as in Theia:** needs an upsampling translator; not worth it for a 14 × 14 student.

Weights are CC-BY-NC-4.0 (research use).
