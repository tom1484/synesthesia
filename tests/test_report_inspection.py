"""Run-name parsing for the inspection tables (dml/report/inspection.py). CPU only."""
from dml.report.inspection import classify


def test_seeded_heldout_and_camera_runs_group_by_policy():
    assert classify("h_rgb_none_act") == {"p": "rgb_none_act", "c": "clean", "objects": "heldout", "seed": "0"}
    assert classify("h_rgb_none_act_s2") == {"p": "rgb_none_act", "c": "clean", "objects": "heldout", "seed": "2"}
    assert classify("h_rgb_dino-da_act-expert_s1")["p"] == "rgb_dino-da_act-expert"
    assert classify("eval_cam_rgb_dino-da_act_shift2cm") == {"p": "rgb_dino-da_act", "c": "shift2cm", "seed": "0", "objects": "all"}
    jit = classify("eval_cam_rgb_dino-da-jitter_act_s0_turn10deg")
    assert (jit["p"], jit["c"], jit["seed"]) == ("rgb_dino-da-jitter_act", "turn10deg", "0")


def test_persistent_noise_is_its_own_condition():
    assert classify("pnoise_depth-policy-v1_blobs0")["c"] == "persistent-blobs0"
    assert classify("pnoise_rgb_dino-da_act-3d_dropout4") == {
        "p": "rgb_dino-da_act-3d", "c": "persistent-dropout4", "seed": "0", "objects": "all"}
    assert classify("noise_rgb_dino-da_act-3d_dropout4")["c"] == "dropout4"


def test_clamped_point_cloud_control_is_an_evaluation():
    assert classify("eval_pc-control-clamp_act-expert_s0")["p"] == "pc-control-clamp_act-expert"
    assert classify("eval_pc-control_act_s0")["p"] == "pc-control_act"
    assert classify("train_rgb_none_act_s0") is None
