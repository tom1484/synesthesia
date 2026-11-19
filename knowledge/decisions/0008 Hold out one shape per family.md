# 0008 Hold out one shape per family

Date: 2026-10-31. Status: accepted (the user's choice for the split; training the expert on all 16 shapes
is upstream's default, recommended by the agent). Resolves the object-split question in
[[project/Open Questions]].

## Decision

- **The object split for set `C` is the pilot split, `c-pilot`** (`dml/cfg/splits/c_pilot.yaml`, already
  the default in `dml/cfg/config.yaml`).
  - Held out, one shape per family: `set_obj5_block`, `set_obj10_thin_block_corner`,
    `set_obj12_cylinder_corner` and `set_obj14_irregular_block_cross`.
  - The other 12 shapes are for training.
  - The name stays `c-pilot`, because the pilot images, their feature caches and the
    encoder pilot record it.
- **The expert trains on all 16 shapes**, as upstream does, with no patch.
- **Everything the compared policies and encoders learn from uses the 12 training shapes only:**
  `expert-demos`, `paired-data` and the training part of `pretrain-images`. Held-out shapes appear only
  in evaluation episodes and in encoder checks and probes.

## Rationale

- **One shape per family** tests generalization to a new shape within every family, rather than to a
  whole unseen family.
- **The split is already in use.** The pilot images and the encoder pilot used it, so their numbers
  stay comparable with what comes next.
- **The expert is not a studied model.** It only produces behavior, and the compared policies never
  see that behavior on held-out shapes, because `expert-demos` and `paired-data` are recorded on
  training shapes. Training it on all 16 needs no change to upstream, and keeps its 16-entry critic
  one-hot and shape embeddings as upstream trains them.

## Consequences

- **The object-selection patch is needed before `expert-demos`, not before the expert.** It has to:
  - limit recording to the training shapes;
  - assign shapes to evaluation episodes;
  - keep the 16-entry one-hot and the embedding lookup unchanged.
- **The expert can be evaluated on held-out shapes too.** That shows how much of the depth policy's
  held-out gap comes from the expert.
- Four of 16 shapes held out leaves one held-out shape per family. Per-family results on held-out
  shapes rest on one shape each.
