# SPDX-License-Identifier: MIT
"""Physics, action-state and rotating-frame checks for the ETH-inspired recipe."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from thing_learns_to_walk.tasks.baseline.locomotion import (
    FIVE_CONTACT_Q,
    STIFFNESS_SCALE,
    FilteredPositionActuator,
    IncrementalPositionAction,
    LiftReward,
    WarmupVelocityCommand,
    WarmupVelocityCommandCfg,
    settled_reference,
    tip_kinematics,
)
from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec
from thing_learns_to_walk.tasks.flat import refined_rewards as flat_rewards
from thing_learns_to_walk.tasks.thumb import refined_rewards as thumb_rewards


@pytest.mark.parametrize("rewards", [flat_rewards, thumb_rewards])
def test_effort_cost_accounts_for_each_motor_limit_and_sign(rewards):
    term = object.__new__(rewards.NormalizedEffortCost)
    term.caps = torch.tensor([0.2, 2.0])
    force = torch.tensor([[0.2, 1.0], [-0.1, -1.0]])
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(actuator_force=force))})
    torch.testing.assert_close(term(env), torch.tensor([1.25, 0.5]))
    term.caps *= 10
    force *= 10
    torch.testing.assert_close(term(env), torch.tensor([1.25, 0.5]))


@pytest.mark.parametrize("rewards", [flat_rewards, thumb_rewards])
def test_stand_motion_penalty_does_not_suppress_small_motion_commands(rewards):
    command = torch.tensor([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0, 0.0, 0.001], [0.0, -0.03, 0.0]])
    velocity = torch.ones(4, 20)
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_command=lambda _: command),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_vel=velocity))},
    )
    torch.testing.assert_close(rewards.stand_motion_cost(env), torch.tensor([1.0, 0.0, 0.0, 0.0]))
    velocity[0] = 0
    assert not rewards.stand_motion_cost(env).any()


def test_tracking_kernel_rejects_zero_progress_recoil_reward():
    from thing_learns_to_walk.tasks.baseline.locomotion import tracking_score

    # Command -0.04: 80% at target, 20% recoiling at +0.16 => zero net motion.
    velocity = torch.tensor([-0.04] * 8 + [0.16] * 2)
    torch.testing.assert_close(velocity.mean(), torch.tensor(0.0))
    error2 = ((velocity + 0.04) / 0.03).square()
    standing_error2 = torch.tensor((0.04 / 0.03) ** 2)
    assert tracking_score(error2).mean() > tracking_score(standing_error2)
    assert tracking_score(error2, "pseudo_huber").mean() < tracking_score(standing_error2, "pseudo_huber")
    assert tracking_score(torch.tensor(0.0), "pseudo_huber") == 1
    large_error = torch.tensor(100.0, requires_grad=True)
    tracking_score(large_error, "pseudo_huber").backward()
    assert torch.isfinite(large_error.grad) and large_error.grad < 0


def test_lift_hold_preserves_reward_without_freezing_global_curriculum(monkeypatch):
    from thing_learns_to_walk.tasks.baseline import locomotion as eth

    command = torch.tensor([[0.04, 0.0, 0.0]])
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.02,
        common_step_counter=24000,
        command_manager=SimpleNamespace(get_command=lambda _: command),
        scene={"finger_contact": SimpleNamespace(data=SimpleNamespace(force=torch.zeros(1, 5, 3)))},
    )
    monkeypatch.setattr(eth, "tip_kinematics", lambda *args: (torch.zeros(1, 5, 3), torch.zeros(1, 5, 3)))

    def reward(hold_steps=None):
        term = LiftReward(None, env)
        term.command[:] = command
        term.contact_seen[:] = True
        term.z[:] = 0.1
        return term(env, None, None, hold_steps=hold_steps)

    early = reward()
    env.common_step_counter = 72000
    late = reward()
    held = reward(24000)
    assert (early > late).all() and (late > 0).all()
    torch.testing.assert_close(held, early)
    assert env.common_step_counter == 72000


def test_raised_stance_uses_nominal_attitude_independent_of_heading():
    from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

    from thing_learns_to_walk.tasks.raised.env_cfg import raised_env_cfg, stance_relative_fall

    reference = raised_env_cfg().events["reset"].params["reference"]
    nominal = torch.tensor(reference["root"][3:]).repeat(3, 1)
    yaw = torch.tensor([0.0, np.pi, 0.0])
    pitch = torch.tensor([0.0, 0.0, np.pi / 4])
    rotation = quat_mul(quat_from_euler_xyz(yaw * 0, pitch, yaw), nominal)

    class Scene(dict):
        env_origins = torch.zeros(3, 3)

    env = SimpleNamespace(
        num_envs=3,
        device="cpu",
        scene=Scene(
            robot=SimpleNamespace(
                data=SimpleNamespace(
                    root_link_quat_w=rotation,
                    root_link_pos_w=torch.tensor(reference["root"][:3]).repeat(3, 1),
                )
            ),
            palm_contact=SimpleNamespace(data=SimpleNamespace(found=torch.zeros(3, 2))),
        ),
    )
    result = stance_relative_fall(env, reference["frame_offset"], reference["root"][2])
    assert result.tolist() == [False, False, True]
    assert min(reference["normal_force_per_finger_n"]) > 0.8


def test_calibration_is_explicit_and_preserves_mass_and_effort_caps():
    stock = floating_hand_spec().compile()
    stiff = floating_hand_spec(STIFFNESS_SCALE).compile()
    np.testing.assert_equal(stock.body_mass, stiff.body_mass)
    np.testing.assert_equal(stock.body_inertia, stiff.body_inertia)
    np.testing.assert_equal(stock.actuator_forcerange, stiff.actuator_forcerange)
    np.testing.assert_allclose(stiff.actuator_gainprm[:, 0], STIFFNESS_SCALE * stock.actuator_gainprm[:, 0])
    assert settled_reference()["max_joint_error_rad"] < 0.02
    from thing_learns_to_walk.tasks.flat.env_cfg import flat_env_cfg

    cfg = flat_env_cfg()
    assert cfg.decimation * cfg.sim.mujoco.timestep == 0.02
    assert "phase" not in cfg.observations["actor"].terms
    assert "state" not in cfg.observations["actor"].terms
    assert cfg.observations["actor"].history_length == 8
    reference = settled_reference(joint_targets=FIVE_CONTACT_Q)
    assert min(reference["normal_force_per_finger_n"]) > 0.15


def test_curriculum_does_not_reward_standing_before_translation_is_trained():
    torch.manual_seed(17)
    term = object.__new__(WarmupVelocityCommand)
    term._env = SimpleNamespace(num_envs=1000, device="cpu", common_step_counter=0)
    term.cfg = WarmupVelocityCommandCfg(limits=(0.05, 0.05, 0.45), max_linear_speed=0.05, resampling_time_range=(6, 10))
    term._command = torch.zeros(1000, 3)
    term._held = torch.zeros(1000, dtype=torch.bool)
    term._has_held_command = False
    term._gui = None
    ids = torch.arange(1000)
    term._resample_command(ids)
    speed = term.command[:, :2].norm(dim=-1)
    assert (speed >= 0.03 - 1e-6).all() and (speed <= 0.05 + 1e-6).all()
    assert not term.command[:, 2].any()
    term._env.common_step_counter = 18000
    term._resample_command(ids)
    speed = term.command[:, :2].norm(dim=-1)
    assert ((speed == 0) | (speed >= 0.03 - 1e-6)).all()
    assert (speed <= 0.05 + 1e-6).all()
    assert (term.command == 0).all(-1).any()
    assert (term.command[:, 2].abs() > 0.1).any()


def test_incremental_target_accumulates_holds_and_respects_joint_limits():
    term = object.__new__(IncrementalPositionAction)
    term.cfg = SimpleNamespace(scale=0.06)
    term._raw_actions = torch.zeros(2, 2)
    term._processed_actions = torch.zeros(2, 2)
    term._target_ids = slice(None)
    term._entity = SimpleNamespace(
        data=SimpleNamespace(joint_pos_limits=torch.tensor([[[-0.6, 0.6], [-0.6, 0.6]]]).repeat(2, 1, 1))
    )
    term.target = torch.tensor([[0.0, 0.2], [-0.1, 0.3]])
    original = term.target.clone()
    action = torch.tensor([[0.5, -0.3], [0.4, 0.2]])
    for _ in range(4):
        term.process_actions(action)
    torch.testing.assert_close(term.target, original + 4 * 0.06 * action.tanh())
    held = term.target.clone()
    term.process_actions(torch.zeros_like(action))
    torch.testing.assert_close(term.target, held)
    for _ in range(100):
        term.process_actions(torch.tensor([[10.0, -10.0], [-10.0, 10.0]]))
    torch.testing.assert_close(term.target, torch.tensor([[0.6, -0.6], [-0.6, 0.6]]))


def test_motor_response_filter_and_partial_reset():
    motor = object.__new__(FilteredPositionActuator)
    motor.filtered = torch.zeros(2, 2)
    motor.initialized = torch.zeros(2, 1, dtype=torch.bool)
    motor._delay_buffer = None
    motor.dt = 0.002
    motor.alpha = 1 - np.exp(-2 * np.pi * 3 * motor.dt)
    motor.speed = torch.tensor([2.8, 2.5])
    command = SimpleNamespace(pos=torch.full((2, 2), 0.4), position_target=torch.full((2, 2), 1.0))
    previous = command.pos.clone()
    for _ in range(100):
        output = motor.compute(command).clone()
        assert ((output - previous).abs() <= motor.speed * motor.dt + 1e-7).all()
        assert (output >= previous).all() and (output <= 1).all()
        previous = output
    preserved = output[1].clone()
    motor.reset(torch.tensor([0]))
    command.pos[0] = 0.2
    command.position_target[0] = 0.2
    output = motor.compute(command)
    torch.testing.assert_close(output[0], torch.full((2,), 0.2))
    assert (output[1] >= preserved).all()


def test_rigid_body_motion_is_not_finger_lift():
    relative = torch.tensor([[[0.02, 0.06, -0.08]]]).expand(2, 5, 3)
    omega = torch.tensor([[1.0, -0.4, 0.7]]).expand(2, 3)
    translation = torch.tensor([[0.03, 0.01, 0.02]]).expand(2, 3)
    root = torch.tensor([[0.3, 0.1, 0.08]]).expand(2, 3)
    data = SimpleNamespace(
        site_pos_w=root[:, None] + relative,
        root_link_pos_w=root,
        root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).expand(2, 4),
        root_link_lin_vel_w=translation,
        root_link_ang_vel_w=omega,
        site_lin_vel_w=translation[:, None] + torch.cross(omega[:, None].expand_as(relative), relative, dim=-1),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, device="cpu")
    positions, velocity = tip_kinematics(env, SimpleNamespace(site_ids=slice(None)), (1, 0, 0, 0))
    torch.testing.assert_close(positions, relative)
    torch.testing.assert_close(velocity, torch.zeros_like(velocity), atol=1e-7, rtol=0)
    # Resetting one environment must not erase the other world's spectral history.
    env.num_envs = 2
    reward = LiftReward(None, env)
    reward.z[:] = 1
    reward.phase[:] = 2
    reward.contact_seen[:] = True
    reward.reset(torch.tensor([0]))
    assert not reward.z[0].any() and not reward.contact_seen[0].any()
    assert reward.phase[0] == 0
    assert reward.z[1].eq(1).all() and reward.contact_seen[1].all()


def test_variants_build_independent_stance_and_reward_configs():
    from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg
    from thing_learns_to_walk.tasks.flat.env_cfg import flat_env_cfg
    from thing_learns_to_walk.tasks.thumb.env_cfg import thumb_env_cfg

    baseline = baseline_env_cfg()
    flat = flat_env_cfg()
    thumb = thumb_env_cfg()
    flat.events["reset"].params["reference"]["footprint"][0][0] += 1
    assert baseline.events["reset"].params["reference"]["footprint"] == thumb.rewards["footprint"].params["reference"]
    assert flat.rewards["footprint"].params["reference"] != baseline.rewards["footprint"].params["reference"]
    assert "kernel" not in baseline.rewards["track_xy"].params
    assert "stand_motion" not in baseline.rewards
    assert flat.rewards["stand_motion"].weight == -0.3
    assert thumb.rewards["stand_motion"].weight == -1.2


def test_flat_and_thumb_keep_independent_reward_implementations(monkeypatch):
    from thing_learns_to_walk.tasks.flat.env_cfg import flat_env_cfg
    from thing_learns_to_walk.tasks.thumb.env_cfg import thumb_env_cfg

    def flat_stop_cost(env):
        return None

    monkeypatch.setattr(flat_rewards, "stand_motion_cost", flat_stop_cost)
    assert flat_env_cfg().rewards["stand_motion"].func is flat_stop_cost
    assert thumb_env_cfg().rewards["stand_motion"].func is thumb_rewards.stand_motion_cost
    assert flat_rewards.NormalizedEffortCost is not thumb_rewards.NormalizedEffortCost
