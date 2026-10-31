# 0007 Rotate about the x axis

Date: 2026-10-31. Status: accepted (the user's choice). Resolves the axis question in
[[project/Open Questions]].

## Decision

- **One axis, x.** R1 trains the privileged teacher for x-axis rotation (`task.env.axis=x`), and every
  dataset and policy after it (D0–D3, P0–P4) uses the same task.
- **Configs:** `dml/cfg/task/axis_x.yaml` is already the default in `dml/cfg/config.yaml`; upstream's
  `scripts/teacher_axis.sh` also uses x.

## Rationale

- **The pilot work is on x.** The R0 smoke teacher, the contact-slot fix
  ([[decisions/0003 Pad axis contact slots to 49]]), D2p and V5 all ran on x, so they carry over.
- **One axis keeps the cost to one teacher**, one P0 and one set of datasets. Each axis needs its own.

## Consequences

- Results are for x-axis rotation only. Other axes are not planned.
- Dataset and checkpoint names use `axis-x` (for example `pretrained/privteacher-axis-x-v1`).
