"""dml.tracking: when W&B turns on, and what the Tracker sends to TensorBoard and W&B."""
import json
import sys
import types

import pytest

pytest.importorskip("torch")
pytest.importorskip("tensorboard")

from dml.paths import run_dirs  # noqa: E402
from dml.stages._main import Run, load_config  # noqa: E402
from dml.tracking import Tracker, have_api_key, resolve_mode  # noqa: E402

KEY = "x" * 40


@pytest.fixture
def no_key(tmp_path, monkeypatch):
    """No W&B settings in the environment; NETRC points at a file that doesn't exist yet."""
    for name in ("WANDB_API_KEY", "WANDB_MODE", "WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))
    return tmp_path / "netrc"


class FakeRun:
    def __init__(self, start_step, **kwargs):
        self.kwargs = kwargs
        self.id, self.project, self.entity = kwargs["id"], kwargs["project"], kwargs["entity"] or "me"
        self.url = f"https://wandb.ai/{self.entity}/{self.project}/runs/{self.id}"
        self.dir, self.step = None, start_step
        self.logged, self.summary, self.exit_code = [], {}, None

    def log(self, metrics, step):
        self.logged.append((step, dict(metrics)))

    def finish(self, exit_code=0):
        self.exit_code = exit_code


@pytest.fixture
def fake_wandb(monkeypatch):
    """A stand-in `wandb` module recording what the Tracker does; `start_step` mimics a resumed run."""
    module = types.ModuleType("wandb")
    module.runs, module.start_step = [], 0

    def init(**kwargs):
        module.runs.append(FakeRun(module.start_step, **kwargs))
        return module.runs[-1]

    module.init = init
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


def make_run(overrides=()):
    return Run("train_encoder", load_config(["exp_id=T0", *overrides]), run_dirs("tracking"))


def test_auto_mode_follows_the_key(no_key, monkeypatch):
    assert not have_api_key() and resolve_mode("auto") == "disabled"
    no_key.write_text(f"machine api.wandb.ai\n  login user\n  password {KEY}\n")
    no_key.chmod(0o600)
    assert have_api_key() and resolve_mode("auto") == "online"
    no_key.unlink()
    monkeypatch.setenv("WANDB_API_KEY", KEY)
    assert resolve_mode("auto") == "online"
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert resolve_mode("auto") == "offline"
    assert resolve_mode("disabled") == "disabled"


def test_online_needs_a_key(no_key):
    with pytest.raises(RuntimeError, match="no W&B API key"):
        resolve_mode("online")
    with pytest.raises(ValueError):
        resolve_mode("on")


def test_disabled_writes_tensorboard_only(workspace, fake_wandb):
    run = make_run()  # the workspace fixture sets WANDB_MODE=disabled
    with Tracker(run, run.dirs.ckpt_dir / "tb") as track:
        track.scalars({"train/main": 1.0}, 1)
        track.summary({"best_val_main": 1.0})
    assert list((run.dirs.ckpt_dir / "tb").glob("events.out.tfevents.*"))
    assert not fake_wandb.runs and not (run.dirs.artifacts_dir / "wandb.json").exists()


def test_online_run_is_named_after_the_run(workspace, no_key, fake_wandb, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", KEY)
    meta = run_dirs().out_dir / "metadata"
    meta.mkdir(parents=True)
    (meta / "run.json").write_text(json.dumps({"instance_alias": "dev", "image_version": "py38-x",
                                               "source": {"git_commit": "abc", "git_dirty": False}}))
    run = make_run(["wandb.project=p", "wandb.tags=[pilot]"])
    with Tracker(run, run.dirs.ckpt_dir / "tb") as track:
        track.scalars({"train/main": 0.5, "train/lr": 1e-3}, 50)
        track.scalars({"val/main": 0.4}, 141)
        track.summary({"best_val_main": 0.4})
    (w,) = fake_wandb.runs
    kw = w.kwargs
    assert kw["id"] == kw["name"] == run.dirs.run_id and kw["resume"] == "allow" and kw["mode"] == "online"
    assert (kw["project"], kw["entity"], kw["group"], kw["job_type"]) == ("p", None, "T0", "train_encoder")
    assert kw["tags"] == ["pilot"] and kw["dir"] == str(run.dirs.out_dir)
    assert kw["config"]["infra"] == {"instance": "dev", "image_version": "py38-x", "gpu": None,
                                     "git_commit": "abc", "git_dirty": False}
    assert kw["config"]["distill"]["batch_size"] == run.cfg.distill.batch_size
    assert w.logged == [(50, {"train/main": 0.5, "train/lr": 1e-3}), (141, {"val/main": 0.4})]
    assert w.summary == {"best_val_main": 0.4} and w.exit_code == 0
    info = json.loads((run.dirs.artifacts_dir / "wandb.json").read_text())
    assert info == {"mode": "online", "entity": "me", "project": "p", "id": run.dirs.run_id, "url": w.url}


def test_resumed_run_skips_steps_it_already_has(workspace, fake_wandb):
    fake_wandb.start_step = 100
    run = make_run(["wandb.mode=offline"])
    with Tracker(run, run.dirs.ckpt_dir / "tb") as track:
        for step in (50, 100, 150):
            track.scalars({"train/main": 1.0}, step)
    assert [s for s, _ in fake_wandb.runs[0].logged] == [100, 150]


def test_a_crash_marks_the_run_failed(workspace, fake_wandb):
    run = make_run(["wandb.mode=offline"])
    with pytest.raises(KeyError):
        with Tracker(run, run.dirs.ckpt_dir / "tb"):
            raise KeyError("boom")
    assert fake_wandb.runs[0].exit_code == 1


def test_wandb_failing_to_start_keeps_tensorboard(workspace, fake_wandb, capsys):
    def init(**kwargs):
        raise ConnectionError("network down")

    fake_wandb.init = init
    run = make_run(["wandb.mode=offline"])
    with Tracker(run, run.dirs.ckpt_dir / "tb") as track:
        track.scalars({"train/main": 1.0}, 1)
    assert track.wandb is None and "W&B failed to start (ConnectionError: network down)" in capsys.readouterr().out
    assert list((run.dirs.ckpt_dir / "tb").glob("events.out.tfevents.*"))


def test_wandb_failing_to_finish_keeps_the_run(workspace, fake_wandb, capsys):
    run = make_run(["wandb.mode=offline"])
    with Tracker(run, run.dirs.ckpt_dir / "tb") as track:
        def finish(exit_code=0):
            raise ConnectionError("network down")

        fake_wandb.runs[0].finish = finish
    assert track.wandb is None and "W&B failed to finish (ConnectionError: network down)" in capsys.readouterr().out


def test_real_wandb_accepts_the_run_offline(workspace, no_key):
    pytest.importorskip("wandb")
    run = make_run(["wandb.mode=offline", "wandb.project=dml-test"])
    with Tracker(run, run.dirs.ckpt_dir / "tb") as track:
        for step in (1, 2, 3):
            track.scalars({"train/main": 1.0 / step}, step)
        track.summary({"best_val_main": 0.3})
    info = json.loads((run.dirs.artifacts_dir / "wandb.json").read_text())
    assert (info["mode"], info["project"], info["id"], info["url"]) == ("offline", "dml-test", run.dirs.run_id, None)
    (local,) = (run.dirs.out_dir / "wandb").glob(f"offline-run-*-{run.dirs.run_id}")
    assert (local / f"run-{run.dirs.run_id}.wandb").stat().st_size > 0
