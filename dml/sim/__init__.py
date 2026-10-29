"""Simulator-side code: the only dml subpackage that imports Isaac Gym.

Isaac Gym must be imported before torch, so a process that uses the simulator
imports this package before anything that imports torch.
"""
import isaacgym  # noqa: F401
