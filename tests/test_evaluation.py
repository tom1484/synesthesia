"""Evaluation metrics (dml/evaluation.py) and the R1 evaluation config, on CPU."""
import math

import pytest

torch = pytest.importorskip("torch")

from dml import paths  # noqa: E402
from dml.evaluation import (axis_rotation, quat_about, quat_mul, rotate_observed_quat, summarize,  # noqa: E402
                            wrap_observed_quat)
from dml.stages._main import load_config  # noqa: E402

X, Y, Z = torch.eye(3)


about = quat_about


def test_rotation_about_the_axis_is_signed_and_right_handed():
    q0 = about(X, 0.0)
    assert axis_rotation(q0, about(X, 0.3), X).item() == pytest.approx(0.3, abs=1e-6)
    assert axis_rotation(q0, about(X, 0.3), -X).item() == pytest.approx(-0.3, abs=1e-6)
    assert axis_rotation(q0, about(X, -0.3), X).item() == pytest.approx(-0.3, abs=1e-6)
    assert axis_rotation(q0, about(Y, 0.3), X).item() == pytest.approx(0.0, abs=1e-6)


def test_rotation_is_measured_in_the_world_frame_from_any_start():
    start = quat_mul(about(Z, 1.0), about(Y, 0.4))
    turned = quat_mul(about(X, 0.25), start)   # a further 0.25 rad about world x
    assert axis_rotation(start, turned, X).item() == pytest.approx(0.25, abs=1e-6)
    assert axis_rotation(start, -turned, X).item() == pytest.approx(0.25, abs=1e-6)   # q and -q agree


def test_tiny_rotations_and_full_turns():
    q0 = about(X, 0.0)
    assert axis_rotation(q0, q0, X).item() == 0.0
    assert axis_rotation(q0, about(X, 1e-7), X).item() == pytest.approx(1e-7, rel=1e-3)
    # two whole turns in 100 steps add up, although the end orientation equals the start
    qs = torch.stack([about(X, 4 * math.pi * k / 100) for k in range(101)])
    assert axis_rotation(qs[:-1], qs[1:], X.expand(100, 3)).sum().item() == pytest.approx(4 * math.pi, rel=1e-5)


def test_rotating_the_observed_quaternion_changes_only_its_four_entries():
    q = quat_mul(about(X, 0.7), about(Z, 0.2))
    obs = torch.cat([torch.arange(5.0).expand(2, 5), torch.stack([q, -q]), torch.ones(2, 3)], dim=1)
    seen = rotate_observed_quat(obs, 5, about(X, math.pi))
    assert torch.equal(seen[:, :5], obs[:, :5]) and torch.equal(seen[:, 9:], obs[:, 9:])
    assert torch.allclose(seen[0, 5:9], quat_mul(about(X, 0.7 + math.pi), about(Z, 0.2)), atol=1e-6)
    assert torch.allclose(seen[1, 5:9], -seen[0, 5:9], atol=1e-6)
    assert torch.equal(obs[0, 5:9], q)   # the input is untouched
    # a half turn and its inverse undo each other exactly, sign included
    back = rotate_observed_quat(seen, 5, about(X, -math.pi))
    assert torch.allclose(back, obs, atol=1e-6)


def test_wrapping_keeps_the_orientation_and_hides_the_start_after_half_a_turn():
    angles = [0.1, 0.1, 0.9, 1.9, 2.1, 3.9]                     # turns about x from identity
    turns = torch.tensor([0.1, 0.6, 0.9, 1.9, 2.1, 3.9])        # rotation so far (env 1 wobbled back)
    obs = torch.cat([torch.zeros(6, 2), torch.stack([about(X, 2 * math.pi * a) for a in angles])], dim=1)
    seen = wrap_observed_quat(obs, 2, turns)
    assert torch.equal(seen[0], obs[0])                          # before half a turn: unchanged
    assert torch.allclose(seen[1, 2:], -obs[1, 2:])              # past it, w > 0 is written as -q
    for i in range(2, 6):
        assert seen[i, 5] <= 0                                   # w <= 0 from then on
        assert torch.allclose(seen[i, 2:], obs[i, 2:]) or torch.allclose(seen[i, 2:], -obs[i, 2:])
    # 1.9 turns now looks like 0.9 turns did, and 2.1 turns like 1.1 turns
    assert torch.allclose(seen[3, 2:], about(X, 2 * math.pi * 0.9), atol=1e-6)
    assert torch.allclose(seen[4, 2:], about(X, 2 * math.pi * 1.1), atol=1e-6)


def episode(obj, reward, steps, causes, turns=0.0):
    return {"object": obj, "reward": reward, "steps": steps, "seconds": steps * 0.1,
            "rotation_rad": turns * 2 * math.pi, "causes": causes}


def test_summarize():
    eps = [episode("a", 100.0, 499, ["timeout"], 1.0), episode("a", 10.0, 20, ["fall", "tilt"]),
           episode("b", 40.0, 81, ["drift"], 0.5), episode("b", -30.0, 50, [])]
    m = summarize(eps, max_seconds=49.9)
    assert m["episodes"] == 4 and m["max_seconds"] == 49.9
    assert m["crr"]["mean"] == pytest.approx(30.0)
    assert m["ttf_s"]["mean"] == pytest.approx((499 + 20 + 81 + 50) * 0.1 / 4)
    assert m["rotation_turns"]["mean"] == pytest.approx(0.375)
    assert m["reward_per_step"] == pytest.approx(120.0 / 650)
    assert m["ended_by"] == {"fall": 0.25, "tilt": 0.25, "drift": 0.25, "timeout": 0.25}
    assert m["ended_by_several"] == 0.25 and m["ended_unexplained"] == 1
    assert m["per_object"]["a"] == {"episodes": 2, "crr_mean": 55.0, "ttf_s_mean": pytest.approx(25.95),
                                    "full_length": 0.5}


def test_r1_config_reads_the_training_runs_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("DML_WORKSPACE", str(tmp_path))
    cfg = load_config(["exp=R1"])
    assert cfg.exp_id == "R1" and cfg.evaluate.episodes == 500 and not cfg.evaluate.stochastic
    assert paths.policy_checkpoint(cfg.driver) == (tmp_path / "checkpoints" / "20261101-171330-R1-full" / "x-axis"
                                                   / "x-axisS1.0_C0.0_M0.02026-11-01_17-13-34-83810/nn/x-axis.pth")
    smoke = load_config([]).driver   # the default driver is a promoted model
    assert paths.policy_checkpoint(smoke) == tmp_path / "pretrained" / "privteacher-axis-x-smoke" / "model.pth"
