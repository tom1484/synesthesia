# 0003 Pad axis contact slots to 49

Date: 2026-10-28. Status: accepted. Resolves the contact-slot question in [[project/Open Questions]].
Context: [[decisions/0002 Axis rotation as the primary task]].

## Decision

`allegro_arm_morb_axis.py` reads net contact forces through `padded_contact_forces()`, which reshapes
them to `(num_envs, num_bodies, 3)` and zero-pads the trailing slots up to 49. All 14 former
`contact_tensor.reshape(-1, 49, 3)` sites use it. The patch is marked `# dml:`.

## Effect on observations

- **Arm-hand bodies:** the arm-hand actor is created first, so bodies 0–46 are the arm-hand links in
  every task.
- **Axis and cross:** body 47 is the object, and slot 48 is always zero.
- **Baoding:** 49 bodies, so nothing is padded and its behavior is unchanged.
- **Tactile sensor contacts** (`sensor_handle_indices`, from `find_actor_rigid_body_handle` on the
  arm-hand actor) index arm-hand bodies only, so the student-visible tactile values are unaffected.
- **Fingertip contacts:** `fingertip_indices` is never filled in upstream (an empty list), so
  `tip_contacts` is empty with or without padding.
- **Critic state:** the padded slot appears only in the critic state's 49-entry all-contacts block, and
  `numStates` keeps its upstream value.

## Rationale

- **It keeps upstream's state layout and network input sizes across all three tasks.** Configs, the
  rl_games network sizes, and any future comparison with Baoding runs need no changes.
- **A constant-zero critic input costs nothing.** The policy (actor) observation doesn't include it.

## Rejected alternatives

- **48 slots for single-object tasks.** This changes `numStates` for axis and cross, and needs task-
  dependent sizing in four `num_states` formulas and every slicing site.
- **Derive the slot count from `num_bodies` everywhere.** It is the most general option, but it is a
  larger change to vendored code for no experimental benefit.
