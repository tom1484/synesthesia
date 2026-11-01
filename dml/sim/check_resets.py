"""Check the reset speed-up patch in the axis task against the upstream code it replaced.

The patch (`# dml:` in `isaacgymenvs/tasks/allegro_arm_morb_axis.py`) changes `reset_idx`
and `pre_physics_step`. This runs upstream's versions of both and then the patched ones
from the same task state and random generator states, and requires every tensor on the
task and every property `reset_idx` randomizes in the simulator to come out identical. It
also checks the patch's per-env object mass copy against the simulator, and times both
versions. Needs Isaac Gym and a GPU:

    git show <commit before the patch>:isaacgymenvs/tasks/allegro_arm_morb_axis.py > upstream_task.py
    python -m dml.sim.check_resets --upstream upstream_task.py

`apply_randomizations` (unchanged, called first in `reset_idx`) is turned off while the two
versions run, so both start from the same randomization schedule.
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import time
import types

import dml.sim  # noqa: F401  (Isaac Gym before torch)

import numpy as np
import torch
from omegaconf import OmegaConf

from dml.paths import REPO_ROOT
from dml.sim.env import compose_upstream, make_task

SHAPE_FIELDS = ("friction", "rolling_friction", "torsion_friction", "restitution", "compliance",
                "thickness", "contact_offset", "rest_offset", "filter")


def load_upstream(path: str):
    spec = importlib.util.spec_from_file_location("upstream_axis_task", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AllegroArmMOAR


def get_rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()


def set_rng(state) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])


def tensors(task) -> dict:
    return {k: v for k, v in vars(task).items() if torch.is_tensor(v)}


def snapshot(task) -> dict:
    return {k: (v, v.clone()) for k, v in tensors(task).items()}


def restore(task, snap: dict) -> None:
    """Put every tensor attribute back: in place while it is the same object (it may view
    simulator memory or another tensor), otherwise by rebinding a copy."""
    for k in set(tensors(task)) - set(snap):
        delattr(task, k)
    for k, (obj, saved) in snap.items():
        if getattr(task, k) is obj:
            obj.copy_(saved)
        else:
            setattr(task, k, saved.clone())


def sim_properties(task) -> list:
    """Per env: object body masses, hand shape properties, object shape properties."""
    gym, out = task.gym, []
    for i, env in enumerate(task.envs):
        handle = gym.find_actor_handle(env, "object")
        masses = [p.mass for p in gym.get_actor_rigid_body_properties(env, handle)]
        objects = task.objects[i] if isinstance(task.objects[i], list) else [task.objects[i]]
        shapes = [[tuple(getattr(p, f) for f in SHAPE_FIELDS) for p in gym.get_actor_rigid_shape_properties(env, a)]
                  for a in [task.arm_hands[i]] + objects]
        out.append((masses, shapes))
    return out


def run(task, call, upstream_cls=None):
    """Call one version; upstream_cls makes `self.reset_idx` resolve to upstream's too."""
    if upstream_cls is not None:
        task.reset_idx = types.MethodType(upstream_cls.reset_idx, task)
    randomize, task.randomize = task.randomize, False
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    finally:
        task.randomize = randomize
        task.__dict__.pop("reset_idx", None)
    return seconds, {k: v.clone() for k, v in tensors(task).items()}, sim_properties(task)


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    equal = a == b
    if a.is_floating_point():
        equal |= a.isnan() & b.isnan()
    return bool(equal.all())


def compare(name: str, task, up, patched) -> bool:
    (t_up, ten_up, sim_up), (t_new, ten_new, sim_new) = up, patched
    ok = True
    # upstream never touches the patch's mass copy; it is checked against the simulator below
    keys = (set(ten_up) | set(ten_new)) - {"object_mass"}
    differ = sorted(k for k in keys if k not in ten_up or k not in ten_new or not same(ten_up[k], ten_new[k]))
    if differ:
        ok = False
        print(f"  {name}: tensors differ: {differ}")
    bad_envs = [i for i, (u, n) in enumerate(zip(sim_up, sim_new)) if u != n]
    if bad_envs:
        ok = False
        print(f"  {name}: simulator properties differ in {len(bad_envs)} envs, first {bad_envs[:5]}")
    if task.object_mass is not None:
        sim_mass = torch.tensor([m[0][0] for m in sim_new], dtype=torch.float, device=task.device)
        if not same(task.object_mass, sim_mass):
            ok = False
            print(f"  {name}: object_mass differs from the simulator in "
                  f"{int((task.object_mass != sim_mass).sum())} envs")
    print(f"  {name}: {'identical' if ok else 'DIFFERENT'}; {len(keys)} tensors, {len(sim_new)} envs; "
          f"upstream {t_up * 1e3:.1f} ms, patched {t_new * 1e3:.1f} ms")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", required=True, help="the task file before the patch")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20, help="random-action steps before each round")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    overrides = list(OmegaConf.load(REPO_ROOT / "dml/cfg/task/axis_x.yaml").upstream)
    task = make_task(compose_upstream(overrides + [f"task.env.numEnvs={a.num_envs}", f"seed={a.seed}",
                                                   "headless=True"]))
    upstream = load_upstream(a.upstream)
    g = torch.Generator(device=task.device).manual_seed(a.seed)

    def actions():
        return torch.rand((task.num_envs, task.num_actions), device=task.device, generator=g) * 2 - 1

    def resets(fraction):
        """Mark a random fraction of envs for reset, on top of those already due."""
        n = int(task.num_envs * fraction)
        task.reset_buf[torch.randperm(task.num_envs, device=task.device, generator=g)[:n]] = 1

    task.reset()
    ok = True
    for r in range(a.rounds):
        for _ in range(a.steps):
            task.step(actions())
        # every round resets a different share of envs, the last one none beyond those due
        resets([0.5, 0.1, 0.02, 0.0][r % 4])
        act = actions()
        print(f"round {r}: {int(task.reset_buf.sum())} of {task.num_envs} envs reset")
        snap, rng = snapshot(task), get_rng()
        up = run(task, lambda: upstream.pre_physics_step(task, act), upstream)
        restore(task, snap)
        set_rng(rng)
        ok &= compare("pre_physics_step", task, up, run(task, lambda: task.pre_physics_step(act)))

    # reset_idx(is_test=True), which pre_physics_step never passes
    resets(0.3)
    ids = task.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    goal_ids = task.reset_goal_buf.nonzero(as_tuple=False).squeeze(-1)
    snap, rng = snapshot(task), get_rng()
    up = run(task, lambda: upstream.reset_idx(task, ids, goal_ids, is_test=True))
    restore(task, snap)
    set_rng(rng)
    ok &= compare("reset_idx(is_test=True)", task, up, run(task, lambda: task.reset_idx(ids, goal_ids, is_test=True)))

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
