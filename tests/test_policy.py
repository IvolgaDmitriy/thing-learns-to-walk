"""Reject silent changes to the interface of stored policies."""

import copy
import json
from functools import partial

import numpy as np
import pytest
from mjlab.tasks.registry import list_tasks, load_env_cfg

from thing_learns_to_walk.hand_adapter import BALANCE_ACTOR_TERMS, DANCE_ACTOR_TERMS
from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.policy import checkpoint_interface, file_sha256, policy_interface, validate_interface
from thing_learns_to_walk.tasks import TASKS
from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec


def configure_motion(cfg, path):
    if cfg.policy_variant == "dance":
        cfg.commands["motion"].motion_file = str(path)
    return cfg


def test_supported_tasks_are_registered():
    assert {task for task in list_tasks() if task.startswith("WujiHand2")} == {
        "WujiHand2-Baseline",
        "WujiHand2-Flat",
        "WujiHand2-GetUp",
        "WujiHand2-Dance",
        "WujiHand2-OK",
        "WujiHand2-Balance",
        "WujiHand2-Balance-v2",
        "WujiHand2-Balance-v3",
        "WujiHand2-Balance-v4",
        "WujiHand2-Balance-v5",
    }


def test_flat_reset_preload_is_an_explicit_policy_compatibility_boundary(dance_motion_file):
    interfaces = {name: policy_interface(configure_motion(load_env_cfg(name), dance_motion_file)) for name in TASKS}
    flat = interfaces["WujiHand2-Flat"]
    with pytest.raises(ValueError, match="actuators"):
        validate_interface(flat, interfaces["WujiHand2-Baseline"])
    assert flat["actuators"][0]["preload_on_reset"]
    assert flat["schema_version"] == 2
    assert "command_limits" not in flat and "max_linear_speed" not in flat


@pytest.mark.parametrize("task", TASKS)
def test_training_and_play_share_policy_interface(task, dance_motion_file):
    train = configure_motion(load_env_cfg(task), dance_motion_file)
    play = configure_motion(load_env_cfg(task, play=True), dance_motion_file)
    validate_interface(policy_interface(train), policy_interface(play))
    if train.policy_variant in ("dance", "ok"):
        assert tuple(train.observations["actor"].terms) == DANCE_ACTOR_TERMS
        assert train.observations["actor"].history_length == 4
        assert train.commands["motion"].sampling_mode == "adaptive"
        assert play.commands["motion"].sampling_mode == "start"
        assert train.sim.mujoco.timestep * train.decimation == 0.02
        assert play.episode_length_s > 1e8
        return
    expected = ["joint_pos", "gravity", "angular_velocity", "last_action", "command"]
    if train.policy_variant in ("balance", "balance_v2", "balance_v3", "balance_v4", "balance_v5"):
        expected = list(BALANCE_ACTOR_TERMS)
        assert expected == ["joint_pos", "gravity", "angular_velocity", "last_action", "command", "joint_vel"]
        assert {"ball_state", "ball_dynamics", "domain_state"} <= train.observations["critic"].terms.keys()
        assert train.commands["twist"].max_linear_speed == 0.10
    elif task != "WujiHand2-GetUp":
        assert train.commands["twist"].max_linear_speed >= 0.16
    assert list(train.observations["actor"].terms) == expected
    history = 16 if "ball_state" in train.observations["critic"].terms else 8
    assert train.observations["actor"].history_length == (
        1 if train.policy_variant in ("balance_v4", "balance_v5") else history
    )
    assert "state" in train.observations["critic"].terms
    assert train.sim.mujoco.timestep * train.decimation == 0.02
    assert "time_out" not in play.terminations


@pytest.mark.parametrize("task", TASKS)
def test_task_factories_train_only_right_and_playback_selects_physical_hand(task, dance_motion_file):
    with pytest.raises(TypeError, match="hand_side"):
        TASKS[task](num_envs=1, hand_side="left")
    right = configure_motion(TASKS[task](num_envs=1, play=True), dance_motion_file)
    before = policy_interface(right)
    left = play_env_cfg(right, "left")
    assert right.hand_side == "right" and left.hand_side == "left"
    validate_interface(before, policy_interface(right))
    validate_interface(before, policy_interface(play_env_cfg(right)))
    # A raw left model is incompatible. Only the explicit playback adapter may
    # bridge it; the ordinary training runner still rejects these weights.
    with pytest.raises(ValueError, match="assets_sha256"):
        validate_interface(before, policy_interface(left))
    assert (
        left.events["reset"].params["reference"]["joint_pos"] == right.events["reset"].params["reference"]["joint_pos"]
    )


@pytest.mark.parametrize("field", ["root_pose", "stance_frame_offset", "default_joint_pos"])
def test_checkpoint_allows_only_roundoff_in_settled_pose(field):
    expected = policy_interface(load_env_cfg("WujiHand2-Flat"))
    actual = copy.deepcopy(expected)
    actual[field][-1] += 3e-13
    validate_interface(expected, actual)
    actual[field][-1] += 1e-9
    with pytest.raises(ValueError, match=field):
        validate_interface(expected, actual)
    actual[field].pop()
    with pytest.raises(ValueError, match=field):
        validate_interface(expected, actual)


def test_timing_and_action_scale_remain_exact():
    expected = policy_interface(load_env_cfg("WujiHand2-OK"))
    actual = copy.deepcopy(expected)
    actual["physics_dt"] += 1e-14
    actual["actions"]["scale"] += 1e-14
    with pytest.raises(ValueError, match="actions, physics_dt"):
        validate_interface(expected, actual)


def test_changed_action_scale_or_joint_order_is_rejected():
    cfg = load_env_cfg("WujiHand2-Flat")
    expected = policy_interface(cfg)
    cfg.actions["joint_pos"].scale *= 2
    with pytest.raises(ValueError, match="actions"):
        validate_interface(expected, policy_interface(cfg))
    altered = copy.deepcopy(expected)
    altered["joint_order"].reverse()
    with pytest.raises(ValueError, match="joint_order"):
        validate_interface(expected, altered)


def test_dance_rejects_the_previous_actor_that_required_global_pose(dance_motion_file):
    cfg = configure_motion(load_env_cfg("WujiHand2-Dance"), dance_motion_file)
    current = policy_interface(cfg)
    actor = cfg.observations["actor"].terms
    assert "anchor_position" not in actor and "anchor_orientation" not in actor and "tip_positions" not in actor
    assert {"anchor_position", "anchor_orientation", "tip_positions"} <= cfg.observations["critic"].terms.keys()
    del actor["reference_gravity"], actor["tip_position_error"]
    for name in ("anchor_position", "anchor_orientation", "tip_positions"):
        actor[name] = copy.deepcopy(cfg.observations["critic"].terms[name])
    with pytest.raises(ValueError, match="actor_terms"):
        validate_interface(current, policy_interface(cfg))


def test_changed_stiffness_is_rejected_even_with_the_same_initial_pose():
    cfg = load_env_cfg("WujiHand2-Flat")
    expected = policy_interface(cfg)
    cfg.scene.entities["robot"].spec_fn = partial(floating_hand_spec, stiffness_scale=1.0)
    with pytest.raises(ValueError, match="spec_parameters"):
        validate_interface(expected, policy_interface(cfg))


@pytest.mark.parametrize("task", ["WujiHand2-Flat", "WujiHand2-GetUp"])
@pytest.mark.parametrize("hand", ["right", "left"])
def test_uniform_drive_gains_and_original_effort_limits(task, hand):
    cfg = play_env_cfg(load_env_cfg(task, play=True), hand)
    model = cfg.scene.entities["robot"].spec_fn().compile()
    baseline = play_env_cfg(load_env_cfg("WujiHand2-Baseline", play=True), hand)
    original = baseline.scene.entities["robot"].spec_fn().compile()
    assert model.nu == 20
    np.testing.assert_array_equal(model.actuator_gainprm[:, 0], 1.0)
    np.testing.assert_array_equal(model.actuator_biasprm[:, 1], -1.0)
    np.testing.assert_array_equal(model.actuator_biasprm[:, 2], -0.02)
    np.testing.assert_array_equal(model.actuator_forcerange, original.actuator_forcerange)


def test_legacy_sidecar_is_bound_to_checkpoint_bytes(tmp_path):
    checkpoint = tmp_path / "model_5000.pt"
    checkpoint.write_bytes(b"original weights")
    interface = {"schema_version": 1}
    sidecar = {"policy_interface": interface, "checkpoints": {checkpoint.name: file_sha256(checkpoint)}}
    (tmp_path / "policy-interface.json").write_text(json.dumps(sidecar))
    assert checkpoint_interface(checkpoint, {}) == interface
    checkpoint.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="SHA-256"):
        checkpoint_interface(checkpoint, {})


def test_unknown_legacy_checkpoint_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no policy interface"):
        checkpoint_interface(tmp_path / "model.pt", {})
