"""Evaluate a policy on simulator episodes the way Robot Synesthesia does (Table I). Needs
Isaac Gym and a GPU.

    train --name R1-eval-s0 -- python -m dml.stages.evaluate exp=R1 seed=0

`evaluate.episodes` environments each run one episode of the task's full length (500 steps
at 10 Hz, 50 s) under the `driver` policy, with its mean actions unless `evaluate.stochastic`.
The task runs as configured for training, randomization (observation and action noise,
gravity, hand stiffness) included, unless `evaluate.overrides` changes it. Writes
artifacts/eval/episodes.jsonl and metrics.json (dml/evaluation.py).
"""
from __future__ import annotations

import dml.sim  # noqa: F401  (Isaac Gym before torch)

import json

from dml.evaluation import summarize
from dml.paths import policy_checkpoint
from dml.sim.driver import PolicyDriver, driver_inputs
from dml.sim.env import compose_upstream, make_task
from dml.sim.evaluate import run_episodes
from dml.stages._main import Run, main


def evaluate(run: Run) -> None:
    cfg, e = run.cfg, run.cfg.evaluate
    upstream = compose_upstream(list(cfg.task.upstream) + [
        f"task.env.numEnvs={e.episodes}", f"seed={cfg.seed}", "headless=True"] + list(e.overrides))
    task = make_task(upstream)
    driver = PolicyDriver(upstream, task, policy_checkpoint(cfg.driver),stochastic=e.stochastic)
    run.log(f"{task.num_envs} episodes of up to {task.max_episode_length} steps, "
            f"{'sampled' if e.stochastic else 'mean'} actions; objects {list(task.used_training_objects)}")

    episodes = run_episodes(task, driver.act, log=run.log)
    with open(run.artifact("eval/episodes.jsonl"), "w") as f:
        f.writelines(json.dumps(ep) + "\n" for ep in episodes)
    # the timeout ends an episode after max_episode_length - 1 steps
    m = summarize(episodes, max_seconds=(task.max_episode_length - 1) * task.dt * task.control_freq_inv)
    run.log(f"CRR {m['crr']['mean']:.1f} ± {m['crr']['std']:.1f}, TTF {m['ttf_s']['mean']:.1f} ± "
            f"{m['ttf_s']['std']:.1f} s, ended by {m['ended_by']}, unexplained {m['ended_unexplained']}")
    run.write_inputs({"policy": driver_inputs(cfg.driver)})
    variant = "+".join(["stochastic" if e.stochastic else "deterministic"] + list(e.overrides))
    run.write_metrics({"policy": driver_inputs(cfg.driver), **m}, variant=variant, split="all-objects")


if __name__ == "__main__":
    main("evaluate", evaluate)
