"""Published training contracts and the explicitly separate Flat extensions."""

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import quat_conjugate, quat_from_euler_xyz, quat_mul

from thing_learns_to_walk.common.schedule import randomization_state
from thing_learns_to_walk.tasks.baseline.locomotion import fallen, lift_anneal_scale


def test_baseline_publishes_all_paper_weights_without_flat_penalties():
    cfg = load_env_cfg("WujiHand2-Baseline")
    expected = {
        "track_xy": 1,
        "track_yaw": 0.5,
        "footprint": -30,
        "lift": 6.25,
        "direction": -0.5,
        "undesired_contact": -1,
        "vertical": -2,
        "angular_xy": -0.05,
        "action_rate": -0.01,
        "torque": -2.5e-5,
        "joint_acceleration": -2.5e-7,
    }
    assert {name: term.weight for name, term in cfg.rewards.items()} == expected
    assert cfg.rewards["track_xy"].params["linear_width"] == 0.1
    assert cfg.rewards["track_yaw"].params["angular_width"] == 0.225
    assert [6.25 * lift_anneal_scale(k * 24) for k in (0, 750, 1000, 2250, 8000)] == pytest.approx(
        [6.25, 6.25, 4.2580754316, 0.625, 0.625]
    )
    assert "hold_steps" not in cfg.rewards["lift"].params


@pytest.mark.parametrize("task", ["WujiHand2-Baseline", "WujiHand2-Flat", "WujiHand2-GetUp"])
def test_training_is_one_fresh_8000_plus_5000_run(task):
    cfg, agent = load_env_cfg(task), load_rl_cfg(task)
    assert agent.initial_checkpoint is None and not agent.resume
    assert agent.max_iterations == 13_000 and agent.num_steps_per_env == 24
    assert agent.algorithm.entropy_coef == 0.005
    assert agent.algorithm.learning_rate == 0.001 and agent.algorithm.schedule == "adaptive"
    assert agent.algorithm.num_learning_epochs == 5 and agent.algorithm.num_mini_batches == 4
    assert agent.algorithm.clip_param == 0.2 and agent.algorithm.gamma == 0.99 and agent.algorithm.lam == 0.95
    assert cfg.randomization.warmup_steps == 8000 * agent.num_steps_per_env
    assert cfg.randomization.ramp_steps == 0
    assert cfg.randomization.level(191_999) == 0 and cfg.randomization.level(192_000) == 1


def test_flat_inherits_the_paper_stance_and_lift_with_its_own_extensions():
    baseline, flat = load_env_cfg("WujiHand2-Baseline"), load_env_cfg("WujiHand2-Flat")
    assert flat.stance_frame_offset == baseline.stance_frame_offset
    assert flat.rewards["track_xy"].params["linear_width"] == 0.1
    assert flat.rewards["track_yaw"].params["angular_width"] == 0.225
    assert flat.rewards["track_xy"].params.get("kernel", "gaussian") == "gaussian"
    assert "hold_steps" not in flat.rewards["lift"].params
    assert flat.rewards["lift"].weight == 6.25
    assert "stand_motion" not in flat.rewards and "normalized_effort" not in flat.rewards
    agent = load_rl_cfg("WujiHand2-Flat")
    assert flat.scene.num_envs == 2048 and (agent.seed, agent.save_interval) == (42, 250)
    assert flat.rewards["unsupported_tip_height"].weight == -0.25
    assert flat.rewards["joint_motion"].weight == -0.12
    assert (flat.gait.unloaded_timeout_s, flat.gait.unloaded_ramp_s) == (0.6, 0.6)
    for name in baseline.rewards:
        assert flat.rewards[name].func is baseline.rewards[name].func
        assert flat.rewards[name].params == baseline.rewards[name].params
        multiplier = 2 if name in ("track_xy", "track_yaw", "footprint", "joint_acceleration") else 1
        assert flat.rewards[name].weight == multiplier * baseline.rewards[name].weight
    assert flat.imu == baseline.imu and flat.randomization == baseline.randomization
    assert load_rl_cfg("WujiHand2-Flat").critic.hidden_dims == (1024, 1024, 512, 256)
    flat.rewards["footprint"].params["reference"][0][0] += 1
    assert flat.rewards["footprint"].params["reference"] != baseline.rewards["footprint"].params["reference"]


def test_paper_commands_use_independent_ranges_without_clipping_the_diagonal():
    cfg = load_env_cfg("WujiHand2-Baseline").commands["twist"]
    env = SimpleNamespace(num_envs=4096, device="cpu", step_dt=0.02, common_step_counter=0)
    term = cfg.build(env)
    ids = torch.arange(env.num_envs)
    term._resample_command(ids)
    assert (term.command[:, 0] >= 0).all() and (term.command[:, 0] <= 0.16).all()
    assert not term.command[:, 2].any()
    assert (term.command[:, :2].norm(dim=-1) > 0.16).any()
    assert term.command[:, :2].norm(dim=-1).max() <= math.sqrt(2) * 0.16
    env.common_step_counter = 18_000
    term._resample_command(ids)
    assert (term.command[:, 1] > 0).any() and (term.command[:, 1] < 0).any()
    assert (term.command[:, 2] > 0).any() and (term.command[:, 2] < 0).any()
    assert term.command[:, 2].abs().max() <= 0.45
    term.set_command(-0.1, 0.16, 0.45)
    assert not term.command[:, 0].any()


def test_flat_commands_include_backward_with_the_baseline_speed_ranges():
    cfg = load_env_cfg("WujiHand2-Flat").commands["twist"]
    env = SimpleNamespace(num_envs=4096, device="cpu", step_dt=0.02, common_step_counter=96_000)
    term = cfg.build(env)
    term._resample_command(torch.arange(env.num_envs))
    assert (term.command > 0).any(0).all() and (term.command < 0).any(0).all()
    assert term.command[:, :2].abs().max() <= 0.16
    assert term.command[:, :2].norm(dim=-1).max() <= math.sqrt(2) * 0.16 + 1e-6
    term.set_command(0.25, -0.25, -0.45)
    torch.testing.assert_close(term.command[:, :2], torch.tensor([0.16, -0.16]).expand(env.num_envs, 2))


def test_flat_inherits_baseline_imu_corruption_from_the_start(monkeypatch):
    from thing_learns_to_walk.common import observations

    cfg = load_env_cfg("WujiHand2-Flat")
    env = SimpleNamespace(cfg=cfg, num_envs=128, device="cpu", common_step_counter=0)
    zeros = torch.zeros(env.num_envs, 3)
    monkeypatch.setattr(observations.mdp, "base_ang_vel", lambda _: zeros)
    state = randomization_state(env)
    state.sample(torch.arange(env.num_envs))
    value = observations.angular_velocity_with_bias(env)
    assert value.any() and value.abs().max() <= 0.004
    env.common_step_counter = 192_000
    state.sample(torch.arange(env.num_envs))
    value = observations.angular_velocity_with_bias(env)
    assert value.abs().max() <= 0.01
    assert value.any() and (state.levels == 1).all()
    cfg.observations["actor"].enable_corruption = False
    assert not observations.angular_velocity_with_bias(env).any()


def test_fall_limits_are_stance_relative_roll_35_and_pitch_30_degrees():
    cfg = load_env_cfg("WujiHand2-Baseline")
    roll = torch.deg2rad(torch.tensor([0.0, 0.0, 36.0, 0.0, 34.0]))
    pitch = torch.deg2rad(torch.tensor([0.0, 0.0, 0.0, 31.0, 29.0]))
    yaw = torch.tensor([0.0, math.pi, 0.0, 0.0, 0.7])
    q_v = quat_from_euler_xyz(roll, pitch, yaw)
    q_off = torch.tensor(cfg.stance_frame_offset).repeat(5, 1)
    q_body = quat_mul(q_v, quat_conjugate(q_off))
    env = SimpleNamespace(
        cfg=cfg,
        num_envs=5,
        device="cpu",
        scene={
            "robot": SimpleNamespace(data=SimpleNamespace(root_link_quat_w=q_body)),
            "palm_contact": SimpleNamespace(data=SimpleNamespace(found=torch.zeros(5, 1))),
        },
    )
    assert fallen(env).tolist() == [False, False, True, True, False]
