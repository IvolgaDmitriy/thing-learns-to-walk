"""Reject silent changes to the interface of stored policies."""

import copy
import json
from functools import partial

import pytest
from mjlab.tasks.registry import list_tasks, load_env_cfg

from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.policy import checkpoint_interface, file_sha256, policy_interface, validate_interface
from thing_learns_to_walk.tasks import TASKS
from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec


def test_supported_tasks_are_registered():
    assert {task for task in list_tasks() if task.startswith("WujiHand2")} == {
        "WujiHand2-Baseline",
        "WujiHand2-Flat",
        "WujiHand2-GetUp",
        "WujiHand2-Dance",
    }


def test_flat_reset_preload_is_an_explicit_policy_compatibility_boundary():
    interfaces = {name: policy_interface(load_env_cfg(name)) for name in ("WujiHand2-Baseline", "WujiHand2-Flat")}
    flat = interfaces["WujiHand2-Flat"]
    with pytest.raises(ValueError, match="actuators"):
        validate_interface(flat, interfaces["WujiHand2-Baseline"])
    assert flat["actuators"][0]["preload_on_reset"]
    assert flat["schema_version"] == 2
    assert "command_limits" not in flat and "max_linear_speed" not in flat


@pytest.mark.parametrize("task", TASKS)
def test_training_and_play_share_policy_interface(task, dance_reference):
    train = load_env_cfg(task)
    play = load_env_cfg(task, play=True)
    if task == "WujiHand2-Dance":
        from thing_learns_to_walk.hand_adapter import DANCE_ACTOR_TERMS

        train.commands["motion"].motion_file = play.commands["motion"].motion_file = str(dance_reference)
        validate_interface(policy_interface(train), policy_interface(play))
        assert list(train.observations["actor"].terms) == list(DANCE_ACTOR_TERMS)
        assert train.observations["actor"].history_length == 4
        return
    validate_interface(policy_interface(train), policy_interface(play))
    expected = ["joint_pos", "gravity", "angular_velocity", "last_action", "command"]
    if task != "WujiHand2-GetUp":
        assert train.commands["twist"].max_linear_speed >= 0.16
    assert list(train.observations["actor"].terms) == expected
    assert train.observations["actor"].history_length == 8
    assert "state" in train.observations["critic"].terms
    assert train.sim.mujoco.timestep * train.decimation == 0.02
    assert "time_out" not in play.terminations


@pytest.mark.parametrize("task", TASKS)
def test_task_factories_train_only_right_and_playback_selects_physical_hand(task, dance_reference):
    with pytest.raises(TypeError, match="hand_side"):
        TASKS[task](num_envs=1, hand_side="left")
    right = TASKS[task](num_envs=1, play=True)
    if task == "WujiHand2-Dance":
        right.commands["motion"].motion_file = str(dance_reference)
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


def test_changed_stiffness_is_rejected_even_with_the_same_initial_pose():
    cfg = load_env_cfg("WujiHand2-Flat")
    expected = policy_interface(cfg)
    cfg.scene.entities["robot"].spec_fn = partial(floating_hand_spec, stiffness_scale=1.0)
    with pytest.raises(ValueError, match="spec_parameters"):
        validate_interface(expected, policy_interface(cfg))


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
