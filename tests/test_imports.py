"""Everything except dml.sim (and the stages that drive it) imports without Isaac Gym."""
import importlib
import pkgutil
import sys

import pytest

import dml

SIM_ONLY = {"dml.sim", "dml.stages.collect", "dml.stages.evaluate", "dml.stages.camera_cost", "dml.stages.check_noise"}


class BlockIsaacGym:
    def find_spec(self, name, path=None, target=None):
        if name == "isaacgym" or name.startswith("isaacgym."):
            raise ImportError(f"{name} is blocked in this test")
        return None


def all_modules():
    for info in pkgutil.walk_packages(dml.__path__, "dml."):
        if not any(info.name == s or info.name.startswith(s + ".") for s in SIM_ONLY):
            yield info.name


@pytest.mark.parametrize("name", sorted(all_modules()))
def test_imports_without_isaacgym(name, monkeypatch):
    if name.startswith("dml.teachers.") and importlib.util.find_spec("transformers") is None:
        pytest.skip("teachers need transformers (feature-extraction environment only)")
    monkeypatch.setattr(sys, "meta_path", [BlockIsaacGym()] + sys.meta_path)
    for loaded in [m for m in sys.modules if m == "isaacgym" or m.startswith("isaacgym.")]:
        monkeypatch.delitem(sys.modules, loaded)
    importlib.import_module(name)
