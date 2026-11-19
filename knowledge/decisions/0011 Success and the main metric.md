# 0011 Success and the main metric

Date: 2026-11-19. Status: accepted (the user left the choice to the agent). Resolves "What counts as
success?" in [[project/Open Questions]].

## Decision

- **Main metric: turns per episode**, the object's total rotation about the x axis, on the held-out
  shapes.
- **Success:** an episode that lasts the full 50 s without the object tilting off its axis, drifting
  away or falling. These are upstream's three early-end conditions.
- **Also reported:**
  - survival time (seconds before the episode ends);
  - how episodes end (tilt, drift, fall or time limit);
  - Robot Synesthesia's reward per episode, for comparison with the paper.
- **Relative score:** an RGB policy's turns as a percentage of the depth policy's turns on the same
  shapes.
- **Protocol:** Robot Synesthesia's, as `dml.stages.evaluate` implements it. 500 episodes of up to
  50 s; each environment runs one episode from a fixed starting state.

## Rationale

- **Turns measure the task directly.** The paper's reward mixes rotation with penalty terms, and a
  policy can survive without rotating, as `expert-v1` did on `set_obj4_block`.
- **Survival to 50 s is the simplest pass/fail** that needs no threshold tuned to results we don't
  have yet. It matches the paper's second number, the time before an episode ends.
- **Upstream's own success counter never fires on this task.**

## Rejected alternatives

- **A minimum number of turns as success.** Any threshold chosen before `expert-v2` exists would be
  arbitrary. Turns are reported in full instead.
- **The paper's reward alone.** It is kept for comparison, but it is not the main metric.
