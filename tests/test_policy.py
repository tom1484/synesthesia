"""The RGB policy, its losses, and train_policy end to end on a tiny paired dataset (CPU)."""
import json

import numpy as np

import pytest
import torch

from conftest import make_paired
from dml.losses.policy import bc_loss, policy_loss
from dml.policies.rgb import RGBPolicy, load_encoder_weights


def tiny_policy(obs_dim=12, num_actions=5):
    return RGBPolicy(obs_dim, num_actions, image_size=32, patch_size=16, token_dim=4, fusion_hidden=32,
                     action_units=(32, 16, 16))


def test_policy_shapes_and_frozen_encoder():
    model = tiny_policy()
    out = model(torch.randint(0, 256, (3, 32, 32, 3), dtype=torch.uint8), torch.randn(3, 12))
    assert out["mu"].shape == (3, 5) and out["fused"].shape == (3, 256)
    model.freeze_encoder()
    model.train()
    assert not model.encoder.training and model.fusion.training
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.actor.parameters())


def test_encoder_weights_load_from_a_distill_checkpoint():
    from dml.encoders.student import DistillStudent
    student = DistillStudent({"t": (8, 2, 2)}, image_size=32, patch_size=16)
    model = tiny_policy()
    load_encoder_weights(model, student.state_dict())
    assert torch.equal(model.encoder.pos_embed, student.encoder.pos_embed)


def test_losses():
    mu, target = torch.zeros(2, 3), torch.full((2, 3), 2.0)  # target clamps to 1
    assert bc_loss(mu, target).item() == pytest.approx(3.0)
    out = {"mu": mu, "fused": torch.ones(2, 256)}
    act = policy_loss(out, target, torch.ones(2, 256), weight=0.0)
    both = policy_loss(out, target, -torch.ones(2, 256), weight=1.0)
    assert act["total"].item() == pytest.approx(3.0)
    assert both["summary_cos"].item() == pytest.approx(2.0)
    assert both["total"].item() > act["total"].item()


@pytest.mark.parametrize("target,encoder,freeze", [("act", "none", False), ("act-3d", "random-frozen", True)])
def test_train_policy_runs_and_resumes(workspace, tmp_path, target, encoder, freeze):
    from dml.stages import _main, train_policy as stage
    make_paired(workspace / "datasets" / "pd")
    argv = ["device=cpu", "policy.dataset=pd", f"policy.target={target}", f"policy.encoder={encoder}",
            f"policy.freeze={freeze}", "policy.image_size=32", "policy.token_dim=4", "policy.fusion_hidden=32",
            "policy.action_units=[32,16,16]", "policy.batch_size=4", "policy.num_workers=0",
            "policy.amp=none", "policy.log_every=1", "policy.heldout_dataset=pd", "policy.save_epochs=[1]",
            "policy.epochs=1"]
    _main.main("train_policy", stage.train_policy, argv=argv)
    ckpt = tmp_path / "ckpt"
    assert (ckpt / "epoch_1.pth").exists()
    state = torch.load(ckpt / "last.pth", map_location="cpu")
    assert state["epoch"] == 1 and state["obs_dim"] == 12 and state["num_actions"] == 5
    _main.main("train_policy", stage.train_policy, argv=argv[:-1] + ["policy.epochs=2"])
    assert torch.load(ckpt / "last.pth", map_location="cpu")["epoch"] == 2
    metrics = json.loads((tmp_path / "out" / "artifacts" / "metrics.json").read_text())
    assert metrics["stage"] == "train_policy" and "bc" in metrics["val"]
    assert [c["epoch"] for c in metrics["heldout_curve"]] == [2] and "bc" in metrics["heldout_curve"][0]


def test_probes_recover_linear_geometry():
    import numpy as np
    from dml.probes.linear import cosine_agreement, geometry_targets, probe_scores, quat_to_rot6
    rng = np.random.default_rng(0)
    q = rng.normal(size=(400, 4))
    rot = quat_to_rot6(q)
    assert np.allclose(rot, quat_to_rot6(-q))  # no sign ambiguity
    pos, tips = rng.normal(size=(400, 3)), rng.normal(size=(400, 4, 3))
    t = geometry_targets(pos, q, tips)
    x = np.concatenate([pos, rot, t["object_minus_fingertips"], rng.normal(size=(400, 5))], axis=1)
    scores = probe_scores(x[:300], {k: v[:300] for k, v in t.items()}, x[300:], {k: v[300:] for k, v in t.items()})
    assert all(scores[k]["r2_test"] > 0.99 for k in ("object_pos", "object_rot6", "object_minus_fingertips"))
    assert cosine_agreement(x, x)["mean"] > 0.999
    # the spin targets: cos/sin of 2 and 4 times the angle about x
    theta = np.linspace(-3, 3, 50)
    qx = np.stack([np.sin(theta / 2), np.zeros(50), np.zeros(50), np.cos(theta / 2)], axis=1)  # xyzw
    tx = geometry_targets(np.zeros((50, 3)), qx, np.zeros((50, 4, 3)))
    assert np.allclose(tx["spin_2x"], np.stack([np.cos(2 * theta), np.sin(2 * theta)], axis=1), atol=1e-9)
    assert np.allclose(tx["spin_4x"], np.stack([np.cos(4 * theta), np.sin(4 * theta)], axis=1), atol=1e-9)


def test_probe_stage_on_depth_summaries(workspace, tmp_path):
    from dml.stages import _main, probe as stage
    make_paired(workspace / "datasets" / "pd")
    make_paired(workspace / "datasets" / "pdh")
    _main.main("probe", stage.probe, argv=["device=cpu", "probe.kind=depth", "probe.fit_dataset=pd",
                                            "probe.test_dataset=pdh"])
    metrics = json.loads((tmp_path / "out" / "artifacts" / "metrics.json").read_text())
    assert set(metrics["probes"]) == {"object_pos", "object_rot6", "object_minus_fingertips", "spin_2x", "spin_4x"}


def test_pointcloud_control_matches_upstream_padding_and_shapes():
    from dml.policies.pointcloud import PADDING_XYZ, PointCloudPolicy, fill_padding
    torch.manual_seed(0)
    cloud = torch.randn(3, 808, 6)
    cloud[0, 10, 0] = PADDING_XYZ[0][0]          # one coordinate matches: upstream replaces the point
    cloud[1, 20:25, :3] = torch.tensor(PADDING_XYZ[1])
    want = cloud.clone()
    for i in range(3):                           # distill_bc_warmup.py's loop
        for v in PADDING_XYZ:
            rows = torch.where(want[i, :, :3] == torch.tensor(v))[0]
            want[i][rows] = want[i, 0, :].clone()
    assert torch.equal(fill_padding(cloud), want)
    model = PointCloudPolicy(obs_dim=12, num_actions=5, action_units=(32, 16, 16))
    out = model(cloud.half(), torch.randn(3, 12))
    assert out["mu"].shape == (3, 5) and out["fused"].shape == (3, 256)


def test_paired_dataset_label_field(workspace):
    from dml.data.datasets import PairedDataset
    root = make_paired(workspace / "datasets" / "pe", depth_action=True)
    own, depth = PairedDataset(root, "train"), PairedDataset(root, "train", label_field="depth_action")
    assert torch.equal(depth[0]["action"], -own[0]["action"])
    assert torch.equal(depth[0]["rgb"], own[0]["rgb"]) and torch.equal(depth[0]["summary"], own[0]["summary"])
    with pytest.raises(ValueError):  # a depth-driven recording has no second set of labels
        PairedDataset(make_paired(workspace / "datasets" / "pd0"), "train", label_field="depth_action")


def test_train_policy_on_depth_labels_of_an_expert_recording(workspace, tmp_path):
    from dml.stages import _main, train_policy as stage
    make_paired(workspace / "datasets" / "pe", depth_action=True)
    argv = ["device=cpu", "policy.dataset=pe", "policy.heldout_dataset=pe", "policy.label_field=depth_action",
            "policy.image_size=32", "policy.token_dim=4", "policy.fusion_hidden=32",
            "policy.action_units=[32,16,16]", "policy.batch_size=4", "policy.num_workers=0",
            "policy.amp=none", "policy.log_every=1", "policy.epochs=1"]
    _main.main("train_policy", stage.train_policy, argv=argv)
    inputs = json.loads((tmp_path / "out" / "artifacts" / "inputs.json").read_text())
    assert inputs["paired"]["label_field"] == "depth_action"


def test_train_policy_pointcloud_control(workspace, tmp_path):
    from dml.stages import _main, train_policy as stage
    make_paired(workspace / "datasets" / "pdc", pointcloud=True)
    argv = ["device=cpu", "policy.dataset=pdc", "policy.input=pointcloud", "policy.target=act",
            "policy.action_units=[32,16,16]", "policy.batch_size=4", "policy.num_workers=0",
            "policy.amp=none", "policy.log_every=1", "policy.epochs=1"]
    _main.main("train_policy", stage.train_policy, argv=argv)
    state = torch.load(tmp_path / "ckpt" / "last.pth", map_location="cpu")
    assert state["policy"]["input"] == "pointcloud" and "local_mlp.0.weight" in state["model"]
    from dml.policies.pointcloud import PointCloudPolicy
    assert PointCloudPolicy.from_checkpoint(state).obs_clamp == 0.0  # the original control: no clamp
    state["policy"]["obs_clamp"] = 5.0
    model = PointCloudPolicy.from_checkpoint(state)
    far = model.obs_mean + 1e4 * model.obs_std  # an input far outside the training data
    assert torch.allclose(model.normalize(far[None]), torch.full((1, model.obs_dim), 5.0))
    with pytest.raises(ValueError):              # the RGB-only dataset has no clouds
        make_paired(workspace / "datasets" / "pdn")
        _main.main("train_policy", stage.train_policy, argv=[a.replace("=pdc", "=pdn") for a in argv])


def test_paired_dataset_blind_and_episode_fraction(workspace):
    from dml.data.datasets import PairedDataset
    root = make_paired(workspace / "datasets" / "pf")
    full, blind = PairedDataset(root, "train"), PairedDataset(root, "train", input_field=None)
    assert blind[0]["rgb"].numel() == 0 and torch.equal(blind[0]["action"], full[0]["action"])
    half = PairedDataset(root, "train", fraction=0.5)
    assert set(half.indices.tolist()) < set(full.indices.tolist())
    env, ep = half.data.read("env_id")[half.indices], half.data.read("episode")[half.indices]
    trajectories = {(int(a), int(b)) for a, b in zip(env, ep)}
    all_env, all_ep = full.data.read("env_id")[full.indices], full.data.read("episode")[full.indices]
    n_all = len({(int(a), int(b)) for a, b in zip(all_env, all_ep)})
    assert len(trajectories) == round(0.5 * n_all)
    # whole trajectories: every frame of a chosen (env, episode) is kept
    keep = {(int(a), int(b)) for a, b in zip(env, ep)}
    assert sum((int(a), int(b)) in keep for a, b in zip(all_env, all_ep)) == len(half)
    assert np.array_equal(PairedDataset(root, "train", fraction=0.5).indices, half.indices)  # fixed seed


def test_train_policy_blind_student(workspace, tmp_path):
    from dml.stages import _main, train_policy as stage
    make_paired(workspace / "datasets" / "pb", depth_action=True)
    argv = ["device=cpu", "policy.dataset=pb", "policy.heldout_dataset=pb", "policy.input=none",
            "policy.label_field=depth_action", "policy.fusion_hidden=32", "policy.action_units=[32,16,16]",
            "policy.batch_size=4", "policy.num_workers=0", "policy.amp=none", "policy.log_every=1", "policy.epochs=1"]
    _main.main("train_policy", stage.train_policy, argv=argv)
    state = torch.load(tmp_path / "ckpt" / "best.pth", map_location="cpu")
    assert state["policy"]["input"] == "none" and not any(k.startswith("encoder.") for k in state["model"])
    from dml.policies.blind import BlindPolicy
    model = BlindPolicy.from_checkpoint(state).eval()
    obs = torch.randn(3, state["obs_dim"])
    out = model(None, obs)
    assert out["mu"].shape == (3, state["num_actions"]) and out["fused"].shape == (3, 256)
    with pytest.raises(ValueError):  # no image feature to match the summary with
        _main.main("train_policy", stage.train_policy, argv=argv + ["policy.target=act-3d"])
    with pytest.raises(ValueError):  # no encoder to load
        _main.main("train_policy", stage.train_policy, argv=argv + ["policy.encoder=enc-dino"])


def test_train_policy_fraction_and_val_every(workspace, tmp_path):
    from dml.stages import _main, train_policy as stage
    make_paired(workspace / "datasets" / "pv")
    argv = ["device=cpu", "policy.dataset=pv", "policy.train_fraction=0.5", "policy.val_every=2",
            "policy.image_size=32", "policy.token_dim=4", "policy.fusion_hidden=32",
            "policy.action_units=[32,16,16]", "policy.batch_size=2", "policy.num_workers=0",
            "policy.amp=none", "policy.log_every=1", "policy.epochs=3", "policy.save_epochs=[1,2,3]"]
    _main.main("train_policy", stage.train_policy, argv=argv)
    ckpt = tmp_path / "ckpt"
    # validated (and checkpointed) after epochs 2 and 3 only
    assert not (ckpt / "epoch_1.pth").exists() and (ckpt / "epoch_2.pth").exists() and (ckpt / "epoch_3.pth").exists()
    assert torch.load(ckpt / "last.pth", map_location="cpu")["epoch"] == 3
    inputs = json.loads((tmp_path / "out" / "artifacts" / "inputs.json").read_text())
    assert inputs["paired"]["train_fraction"] == 0.5


def test_fit_summary(workspace, tmp_path):
    from dml.stages import _main, fit_summary as stage
    from dml.policies.summary_predictor import SummaryPredictor
    make_paired(workspace / "datasets" / "ps")
    argv = ["device=cpu", "fit_summary.dataset=ps", "fit_summary.heldout_dataset=ps", "fit_summary.hidden=[16]",
            "fit_summary.epochs=2", "fit_summary.batch_size=4"]
    _main.main("fit_summary", stage.fit_summary, argv=argv)
    state = torch.load(tmp_path / "ckpt" / "summary_predictor.pth", map_location="cpu")
    assert set(state["r2"]) == {"train", "val", "heldout"} and set(state["ridge_r2"]) == set(state["r2"])
    model = SummaryPredictor.from_state(state).eval()
    out = model(torch.randn(5, state["obs_dim"]))
    assert out.shape == (5, 256)
    # an all-zero network predicts the training mean on the summary's own scale
    for prm in model.net.parameters():
        torch.nn.init.zeros_(prm)
    assert torch.allclose(model(torch.randn(2, state["obs_dim"])), model.sum_mean.expand(2, -1))
    metrics = json.loads((tmp_path / "out" / "artifacts" / "metrics.json").read_text())
    assert len(metrics["curve"]) == 2


def test_summary_interventions():
    from dml.policies.summary_predictor import SummaryPredictor, summary_fn
    assert summary_fn("clean") is None
    s = torch.arange(6.0)[:, None].expand(6, 256).clone()
    shuffled = summary_fn("shuffled")(None, s)
    assert sorted(shuffled[:, 0].tolist()) == s[:, 0].tolist()  # the same summaries, reassigned
    with pytest.raises(ValueError):
        summary_fn("predicted")  # needs a predictor
    with pytest.raises(ValueError):
        summary_fn("zeros")
    model = SummaryPredictor(12, 256, (8,)).eval()
    model.sum_mean.fill_(3.0)
    assert torch.equal(summary_fn("mean", model)(torch.randn(4, 12), s[:4]), torch.full((4, 256), 3.0))
    obs = torch.randn(4, 12)
    with torch.no_grad():
        assert torch.allclose(summary_fn("predicted", model)(obs, s[:4]), model(obs))
