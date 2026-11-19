# 0007 Rotate about the x axis

Date: 2026-10-31. Status: accepted (the user's choice). Resolves the axis question in
[[project/Open Questions]].

## Decision

- **One axis, x.** The expert is trained for x-axis rotation (`task.env.axis=x`), and every dataset
  and policy after it uses the same task.
- **Configs:** `dml/cfg/task/axis_x.yaml` is already the default in `dml/cfg/config.yaml`; upstream's
  `scripts/teacher_axis.sh` also uses x.

## Rationale

- **The pilot work is on x.** The smoke expert, the contact-slot fix
  ([[decisions/0003 Pad axis contact slots to 49]]), the pilot images and the encoder pilot all ran on
  x, so they carry over.
- **One axis keeps the cost to one expert**, one depth policy and one set of datasets. Each axis needs its own.

## Consequences

- Results are for x-axis rotation only. Other axes are not planned.
- Names before 2026-11-19 carry `axis-x` (for example `pretrained/privteacher-axis-x-smoke`). Newer
  names drop it, since there is only one axis.
