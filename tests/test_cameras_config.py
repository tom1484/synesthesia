"""Policy camera and color configs, and the body grouping, without Isaac Gym."""
import ast
from pathlib import Path

from dml.stages._main import load_config

CAMERAS = Path(__file__).resolve().parent.parent / "dml" / "sim" / "cameras.py"


def _body_group():
    # dml.sim.cameras imports isaacgym; pull the pure function out of its source instead.
    tree = ast.parse(CAMERAS.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_body_group")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(CAMERAS), "exec"), ns)
    return ns["_body_group"]


def test_body_groups_cover_the_robot():
    group = _body_group()
    assert [group(n) for n in ("world", "link_base", "link1", "link6")] == ["arm"] * 4
    assert [group(n) for n in ("base_link", "palm", "palm_center", "link_0.0", "link_15.0")] == ["hand"] * 5
    assert group("link_3.0_tip") == "fingertip"
    assert group("link_3.0_tip_fsr") == group("link_0.0_fsr") == "touch_pad"


def test_policy_camera_config():
    cfg = load_config(["cameras=policy", "driver=expert_v2", "task=axis_x_pc"])
    assert (cfg.cameras.width, cfg.cameras.height, cfg.cameras.fov) == (224, 224, 69.4)
    assert set(cfg.colors) == {"arm", "hand", "fingertip", "touch_pad", "object"}
    assert "task.env.hideObjectRot=True" in list(cfg.driver.upstream)
    assert "task.env.legacy_obs=False" in list(cfg.task.upstream)
