"""Reject silent changes to the interface of stored policies."""

import copy
import json
from functools import partial

import pytest
from mjlab.tasks.registry import list_tasks, load_env_cfg

from thing_learns_to_walk.policy import checkpoint_interface, file_sha256, policy_interface, validate_interface
from thing_learns_to_walk.tasks import TASKS
from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec


def test_all_four_hand_tasks_are_registered():
    assert {task for task in list_tasks() if task.startswith("WujiHand2")} == {
        "WujiHand2-Baseline",
        "WujiHand2-Flat",
        "WujiHand2-Thumb",
        "WujiHand2-Raised",
    }


def test_flat_and_thumb_share_an_interface_and_raised_requires_its_own_weights():
    interfaces = {name: policy_interface(load_env_cfg(name)) for name in TASKS}
    flat = interfaces["WujiHand2-Flat"]
    validate_interface(flat, interfaces["WujiHand2-Baseline"])
    validate_interface(flat, interfaces["WujiHand2-Thumb"])
    with pytest.raises(ValueError, match="root_pose"):
        validate_interface(flat, interfaces["WujiHand2-Raised"])


@pytest.mark.parametrize("task", TASKS)
def test_training_and_play_share_policy_interface(task):
    train = load_env_cfg(task)
    play = load_env_cfg(task, play=True)
    validate_interface(policy_interface(train), policy_interface(play))
    assert list(train.observations["actor"].terms) == [
        "joint_pos",
        "gravity",
        "angular_velocity",
        "last_action",
        "command",
    ]
    assert train.observations["actor"].history_length == 8
    assert "state" in train.observations["critic"].terms
    assert train.sim.mujoco.timestep * train.decimation == 0.02
    assert "time_out" not in play.terminations
    assert train.commands["twist"].max_linear_speed == 0.05


@pytest.mark.parametrize("task", TASKS)
def test_left_training_and_play_match_but_reject_right_checkpoint(task):
    train = TASKS[task](num_envs=1, hand_side="left")
    play = TASKS[task](num_envs=1, play=True, hand_side="left")
    right = load_env_cfg(task)
    assert train.hand_side == play.hand_side == "left"
    validate_interface(policy_interface(train), policy_interface(play))
    with pytest.raises(ValueError, match="assets_sha256"):
        validate_interface(policy_interface(train), policy_interface(right))
    reference = train.events["reset"].params["reference"]
    assert sum(reference["normal_force_per_finger_n"]) > 0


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
