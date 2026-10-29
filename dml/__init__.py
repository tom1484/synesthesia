"""Research code for distilling spatial vision into an RGB-and-tactile policy.

Layout and conventions: knowledge/plans/Experiment Code Layout.md. Only `dml.sim`
imports Isaac Gym; every other subpackage runs on a CPU without it. This file
imports nothing, so `import dml` never pulls in torch before Isaac Gym.
"""
