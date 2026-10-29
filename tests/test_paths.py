from pathlib import Path

import pytest

from dml import paths


def test_run_dirs_from_infra(monkeypatch, tmp_path):
    monkeypatch.setenv("MLINFRA_RUN_ID", "20261028-000000-x")
    monkeypatch.setenv("MLINFRA_CKPT_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("MLINFRA_OUT_DIR", str(tmp_path / "o"))
    d = paths.run_dirs("x")
    assert d.run_id == "20261028-000000-x" and not d.is_local
    assert d.ckpt_dir == tmp_path / "c" and d.artifacts_dir == tmp_path / "o" / "artifacts"


def test_run_dirs_local_fallback(monkeypatch):
    monkeypatch.delenv("MLINFRA_RUN_ID", raising=False)
    d = paths.run_dirs("dbg")
    assert d.is_local and d.run_id.endswith("-dbg")
    assert d.ckpt_dir.parent.parent == paths.REPO_ROOT / "runs"


def test_workspace_override(monkeypatch, tmp_path):
    monkeypatch.setenv("DML_WORKSPACE", str(tmp_path))
    assert paths.dataset_dir("a-b.c_1") == tmp_path / "datasets" / "a-b.c_1"
    assert paths.pretrained_dir("m") == Path(tmp_path) / "pretrained" / "m"


@pytest.mark.parametrize("bad", ["a/b", "", "a b", "../x"])
def test_names_are_flat(bad):
    with pytest.raises(ValueError):
        paths.check_name(bad)
