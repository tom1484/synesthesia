"""Linear 3D probes and summary agreement (Paper Plan 3.3; Experiment Plan steps 7 and 10).

A probe is ridge regression from a representation (an RGB policy's fused vector, the depth policy's
3D summary, or an encoder's pooled patch features) to geometry, fitted on training shapes and scored
on held-out shapes:

- object position (3);
- object orientation as the first two columns of its rotation matrix (6): continuous, and without the
  quaternion's sign ambiguity;
- object position relative to each fingertip (fingertips x 3);
- the spin angle theta about x (the task's axis; from the object's y axis in the y-z plane) as cos/sin of
  2 theta and of 4 theta: what a camera can see of a shape with 180 or 90 degree symmetry, which the full
  orientation (rot6) is not (added for the results inspection, 2026-11-24).

Scores are R^2 per target group (1 = perfect, 0 = no better than the held-out mean).
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def quat_to_rot6(q_xyzw: np.ndarray) -> np.ndarray:
    """(N, 4) xyzw quaternions -> (N, 6): the rotation matrix's first two columns."""
    q = q_xyzw / np.linalg.norm(q_xyzw, axis=1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    c0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=1)
    c1 = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=1)
    return np.concatenate([c0, c1], axis=1)


def geometry_targets(object_pos: np.ndarray, object_quat: np.ndarray, fingertip_pos: np.ndarray) -> Dict[str, np.ndarray]:
    rel = (object_pos[:, None, :] - fingertip_pos).reshape(len(object_pos), -1)
    rot6 = quat_to_rot6(object_quat.astype(np.float64))
    theta = np.arctan2(rot6[:, 5], rot6[:, 4])  # the rotated y axis (second column) in the y-z plane
    return {"object_pos": object_pos.astype(np.float64), "object_rot6": rot6,
            "object_minus_fingertips": rel.astype(np.float64),
            "spin_2x": np.stack([np.cos(2 * theta), np.sin(2 * theta)], axis=1),
            "spin_4x": np.stack([np.cos(4 * theta), np.sin(4 * theta)], axis=1)}


class Ridge:
    """Ridge regression on standardized features, with an intercept (closed form)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Ridge":
        x = np.asarray(x, np.float64)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-8
        z = (x - self.mu) / self.sd
        self.y_mean = y.mean(0)
        a = z.T @ z + self.alpha * len(z) * np.eye(z.shape[1])
        self.w = np.linalg.solve(a, z.T @ (y - self.y_mean))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, np.float64) - self.mu) / self.sd) @ self.w + self.y_mean


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean(0)) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def probe_scores(train_x: np.ndarray, train_targets: Dict[str, np.ndarray], test_x: np.ndarray,
                 test_targets: Dict[str, np.ndarray], alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)) -> Dict[str, Dict[str, float]]:
    """For each target group: alpha chosen on a held-back fifth of the training data, then refitted on
    all of it; returns R^2 on the training fit and on the test (held-out shapes) data."""
    n = len(train_x)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    cut = max(1, n // 5)
    va, tr = perm[:cut], perm[cut:]
    out = {}
    for name, y in train_targets.items():
        best = max(alphas, key=lambda a: r2(y[va], Ridge(a).fit(train_x[tr], y[tr]).predict(train_x[va])))
        model = Ridge(best).fit(train_x, y)
        out[name] = {"alpha": best, "r2_train": r2(y, model.predict(train_x)),
                     "r2_test": r2(test_targets[name], model.predict(test_x))}
    return out


def cosine_agreement(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Mean and std of the per-sample cosine similarity between two (N, D) arrays."""
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    c = (a * b).sum(1)
    return {"mean": float(c.mean()), "std": float(c.std())}
