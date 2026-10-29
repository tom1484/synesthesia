# 0005 Start pretraining with DINOv2 and CLIP

Date: 2026-10-28. Status: accepted (the user's choice). Experiment: V5 in [[experiments/Experiment Matrix]].
Method notes: [[papers/Theia]].

## Decision

- **The first visual pretraining run (V5)** distills DINOv2 and CLIP into a from-scratch ViT-Tiny,
  following Theia's recipe as closely as our setting allows.
  - Teachers: `facebook/dinov2-large` and `openai/clip-vit-large-patch14`, the same checkpoints Theia
    uses.
  - Ported from Theia: the light-conv translators, per-channel target normalization, the
    0.9 cos + 0.1 smooth-L1 loss, and AdamW with warmup and then a constant learning rate.
- **V5 is an addition to the proposal's recipes, not a replacement.** The proposal lists DINOv2 (V2),
  DINOv2 + SAM (V3) and DINOv2 + SAM + Depth Anything (V4). V0–V4 keep their IDs and remain planned.
- **The first images are a pilot (D2p).** The R0 smoke teacher drives, under a provisional object
  split. Encoders trained on D2p are pipeline checks, not results.

## Rationale

- **It is the simplest training available now.** Visual pretraining needs only images, not R1 or P0.
- **The user chose to start with DINOv2 + CLIP.** It is part of Theia's default mix (`cdiv`), so its
  translator sizes (16×16×1024 for both) and loss behavior are known from Theia. Depth Anything and SAM
  bring 64×64 targets and more extraction cost.

## Consequences

- **A recipe outside the proposal.** Its policy results (P1/P2 with V5) are interpreted as extra
  evidence on RQ1 (which teacher combination helps control), not as one of the proposal's conditions.
- **D2p's images are less diverse than D2's will be.** Episodes last about 25 steps on average because
  the smoke teacher drops the object quickly, and the four held-out shapes are a placeholder.
