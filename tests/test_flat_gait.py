"""Flat command coverage, startup preload and useful support objectives."""

from types import SimpleNamespace

import pytest
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import ContactMatch
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.buffers import DelayBuffer

from thing_learns_to_walk.tasks.flat import rewards
from thing_learns_to_walk.tasks.flat.contact import PadContactSensor, PadContactSensorCfg, support_patch
from thing_learns_to_walk.tasks.flat.control import PreloadedPositionActuator, PreloadedPositionActuatorCfg


def test_immediate_mixture_covers_pure_mixed_stop_and_held_commands():
    cfg = load_env_cfg("WujiHand2-Flat").commands["twist"]
    cfg.bootstrap_steps = cfg.mixed_ramp_steps = cfg.bootstrap_ramp_steps = 0
    env = SimpleNamespace(num_envs=4096, device="cpu", common_step_counter=0, step_dt=0.02)
    term = cfg.build(env)
    ids = torch.arange(env.num_envs)
    for step in (0, 18_000):
        env.common_step_counter = step
        term._resample_command(ids)
        c = term.command
        stopped = (c == 0).all(-1)
        assert 0.12 < stopped.float().mean() < 0.18
        assert (c[:, 0] < 0).any() and (c[:, 0] > 0).any()
        assert ((c[:, 0] != 0) & (c[:, 1:] == 0).all(-1)).any()
        assert ((c[:, 1] != 0) & (c[:, (0, 2)] == 0).all(-1)).any()
        if step == 0:
            assert not c[:, 2].any()
        else:
            assert (c != 0).all(-1).any()
            assert ((c[:, :2] == 0).all(-1) & (c[:, 2] != 0)).any()
            assert (c[:, 2] > 0).any() and (c[:, 2] < 0).any()
    term.set_command(-0.1, 0.05, 0.2, env_ids=torch.tensor([0]))
    held = term.command[0].clone()
    term._resample_command(ids)
    torch.testing.assert_close(term.command[0], held, atol=0, rtol=0)


def test_optional_command_bootstrap_matches_baseline_then_blends_without_losing_held_commands():
    cfg = load_env_cfg("WujiHand2-Flat").commands["twist"]
    cfg.mixed_ramp_steps = 0
    cfg.bootstrap_steps = cfg.bootstrap_ramp_steps = 36_000
    env = SimpleNamespace(num_envs=4096, device="cpu", common_step_counter=0, step_dt=0.02)
    term = cfg.build(env)
    paper = load_env_cfg("WujiHand2-Baseline").commands["twist"].build(env)
    ids = torch.arange(env.num_envs)
    for step in (0, 18_000, 35_999):
        env.common_step_counter = step
        torch.manual_seed(91)
        term._resample_command(ids)
        torch.manual_seed(91)
        paper._resample_command(ids)
        torch.testing.assert_close(term.command, paper.command, rtol=0, atol=0)
        assert term.bidirectional_fraction == 0
    for step, probability in ((54_000, 0.5), (72_000, 1)):
        env.common_step_counter = step
        term._resample_command(ids)
        assert term.bidirectional_fraction == probability
        stopped = (term.command == 0).all(-1).float().mean()
        assert stopped == pytest.approx(0.15 * probability, abs=0.025)
        assert (term.command[:, 0] < 0).any() and (term.command[:, 0] > 0).any()
    term.set_command(-0.08, 0.04, 0.1, env_ids=torch.tensor([0]))
    held = term.command[0].clone()
    env.common_step_counter = 0
    term._resample_command(ids)
    torch.testing.assert_close(term.command[0], held, rtol=0, atol=0)
    # No private curriculum state: native restoration of the global clock suffices.
    env.common_step_counter = 54_000
    assert cfg.build(env).bidirectional_fraction == 0.5


def test_default_mixed_ramp_introduces_both_signs_before_pure_modes_and_stops():
    cfg = load_env_cfg("WujiHand2-Flat").commands["twist"]
    env = SimpleNamespace(num_envs=8192, device="cpu", common_step_counter=0, step_dt=0.02)
    term = cfg.build(env)
    ids = torch.arange(env.num_envs)
    torch.manual_seed(19)
    for step, negative_fraction, bidirectional in ((36_000, 0, 0), (54_000, 0.25, 0.5), (72_000, 0.5, 1)):
        env.common_step_counter = step
        term._resample_command(ids)
        assert term.bidirectional_fraction == bidirectional
        assert term.full_mixture_fraction == 0
        assert (term.command[:, 0] < 0).float().mean() == pytest.approx(negative_fraction, abs=0.025)
        assert (term.command[:, :2] != 0).all(-1).float().mean() > 0.999
    for step, full in ((84_000, 0.5), (96_000, 1)):
        env.common_step_counter = step
        term._resample_command(ids)
        assert term.bidirectional_fraction == 1
        assert term.full_mixture_fraction == full
        stopped = (term.command == 0).all(-1).float().mean()
        assert stopped == pytest.approx(0.15 * full, abs=0.025)
        assert ((term.command[:, :2] == 0).all(-1) & (term.command[:, 2] != 0)).any()
    term.set_command(-0.08, 0.04, 0.1, env_ids=torch.tensor([0]))
    held = term.command[0].clone()
    for step in (0, 54_000, 84_000):
        env.common_step_counter = step
        term._resample_command(ids)
        torch.testing.assert_close(term.command[0], held, rtol=0, atol=0)
    assert cfg.build(env).bidirectional_fraction == 1
    assert cfg.build(env).full_mixture_fraction == 0.5
    cfg.mixed_ramp_steps = -1
    with pytest.raises(ValueError, match="nonnegative"):
        cfg.validate()


def test_preload_initializes_both_filter_and_transport_buffer_and_isolates_partial_reset():
    motor = object.__new__(PreloadedPositionActuator)
    motor.cfg = PreloadedPositionActuatorCfg(target_names_expr=(".*",))
    nominal = torch.tensor([[0.8, -0.9], [0.6, -0.7]])
    motor.entity = SimpleNamespace(data=SimpleNamespace(default_joint_pos=nominal))
    motor._target_ids = torch.arange(2)
    motor.filtered = torch.zeros_like(nominal)
    motor.initialized = torch.zeros(2, 1, dtype=torch.bool)
    motor._delay_buffer = DelayBuffer(min_lag=4, max_lag=4, batch_size=2)
    motor.dt, motor.alpha = 0.005, 0.09
    motor.speed = torch.tensor([2.8, 2.5])
    motor.reset()
    zeros = torch.zeros_like(nominal)
    command = ActuatorCmd(nominal + 0.2, zeros, zeros, nominal - 0.01, zeros)
    for _ in range(4):
        torch.testing.assert_close(motor.compute(motor.apply_delay(command)), nominal, atol=0, rtol=0)
    motor.compute(motor.apply_delay(command))
    old_filtered = motor.filtered[1].clone()
    old_delay = motor._delay_buffer.peek()[1].clone()
    motor.reset(torch.tensor([0]))
    torch.testing.assert_close(motor.filtered[0], nominal[0], atol=0, rtol=0)
    torch.testing.assert_close(motor.filtered[1], old_filtered, atol=0, rtol=0)
    torch.testing.assert_close(motor._delay_buffer.peek()[1], old_delay, atol=0, rtol=0)


def test_support_patch_rejects_dip_nail_and_side_contacts_but_accepts_pad_and_tip():
    cfg = PadContactSensorCfg(name="pad", primary=ContactMatch(mode="body", pattern="finger"))
    position = torch.tensor(
        [
            [0.0, 0.004, -0.017],  # Pad face.
            [0.0, -0.005, -0.025],  # Rounded distal end.
            [0.0, 0.004, -0.001],  # Near DIP.
            [0.0, -0.004, -0.017],  # Nail side.
            [0.007, 0.0, -0.024],  # Side near the tip, with a lateral normal.
            [0.02, 0.0, -0.025],  # Outside physical finger width.
            [0.0, 0.0, -0.040],  # Beyond the distal end.
        ]
    )
    normal = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [0.0, -0.6, -0.8],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    result = support_patch(position, normal, torch.tensor([0.0, 0.0, -1.0]), 0.025, torch.tensor([0.0, 1.0, 0.0]), cfg)
    assert result.tolist() == [True, True, False, False, False, False, False]


def test_load_qualification_rejects_brief_taps_and_holds_hysteresis():
    cfg = PadContactSensorCfg(name="pad", primary=ContactMatch(mode="body", pattern="finger"))
    sensor = PadContactSensor(cfg)
    for name in ("valid_force", "invalid_force", "contact_time", "unloaded_time"):
        setattr(sensor, name, torch.zeros(2, 5))
    sensor.loaded = torch.zeros(2, 5, dtype=torch.bool)
    sensor.qualified = torch.zeros_like(sensor.loaded)
    sensor.unloaded_time[:] = 1
    sensor.valid_force[:] = 0.2
    for _ in range(5):
        sensor.update_loads(0.01)
    assert not sensor.qualified.any() and sensor.unloaded_time.min() > 1
    sensor.update_loads(0.01)
    assert sensor.qualified.all() and not sensor.unloaded_time.any()
    sensor.valid_force[:] = 0.12
    sensor.update_loads(0.01)
    assert sensor.qualified.all()
    sensor.valid_force[:] = 0.09
    sensor.update_loads(0.01)
    assert not sensor.loaded.any() and not sensor.qualified.any()
    before = sensor.unloaded_time[1].clone()
    sensor.reset(torch.tensor([0]))
    assert not sensor.unloaded_time[0].any()
    torch.testing.assert_close(sensor.unloaded_time[1], before)


def test_stop_cost_waits_for_braking_and_penalizes_constant_nonzero_increments(monkeypatch):
    command = torch.zeros(2, 3)
    body_velocity = torch.zeros_like(command)
    monkeypatch.setattr(rewards.mdp, "walking_velocity", lambda _: body_velocity)
    env = SimpleNamespace(
        cfg=SimpleNamespace(gait=rewards.GaitCfg()),
        num_envs=2,
        device="cpu",
        common_step_counter=0,
        step_dt=0.02,
        command_manager=SimpleNamespace(get_command=lambda _: command),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_vel=torch.ones(2, 20)))},
        action_manager=SimpleNamespace(action=torch.full((2, 20), 0.3)),
    )
    assert not rewards.stop_gate(env).any()
    for step in range(1, 51):
        env.common_step_counter = step
        rewards.stop_gate(env)
        rewards.stop_gate(env)  # Multiple consumers cannot advance the timer twice.
    torch.testing.assert_close(rewards.task_state(env).stop_elapsed, torch.ones(2), atol=1e-6, rtol=0)
    assert (rewards.stop_joint_speed(env) > 0).all()
    assert (rewards.stop_target_increment(env) > 0).all()
    command[0, 0] = 0.001
    body_velocity[1, 0] = 0.3
    assert rewards.stop_joint_speed(env)[0] == 0
    assert rewards.stop_joint_speed(env)[1] < 1e-6
    rewards.task_state(env).reset(torch.tensor([1]))
    assert rewards.task_state(env).stop_elapsed[1] == 0


def test_participation_is_per_finger_and_does_not_force_steps_at_stop():
    command = torch.tensor([[0.08, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ages = torch.tensor([[0.0, 0.0, 0.0, 4.0, 0.0], [4.0, 4.0, 4.0, 4.0, 4.0]])
    env = SimpleNamespace(
        cfg=SimpleNamespace(gait=rewards.GaitCfg()),
        scene={"pad_contact": SimpleNamespace(unloaded_time=ages)},
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    torch.testing.assert_close(rewards.unloaded_fingers(env), torch.tensor([0.2, 0.0]))


def test_soft_limits_and_wrong_support_costs_distinguish_safe_positions_and_contacts():
    cfg = rewards.GaitCfg()
    robot = SimpleNamespace(
        joint_pos=torch.tensor([[0.0, 0.96], [-1.0, 0.0]]),
        joint_pos_limits=torch.tensor([[[-1.0, 1.0], [-1.0, 1.0]]]).expand(2, -1, -1),
    )
    pad = SimpleNamespace(
        valid_force=torch.tensor([[0.0, 2.0], [0.0, 0.0]]),
        invalid_force=torch.tensor([[0.0, 0.0], [2.0, 0.0]]),
        cfg=SimpleNamespace(force_on_n=0.15),
    )
    env = SimpleNamespace(
        cfg=SimpleNamespace(gait=cfg), scene={"robot": SimpleNamespace(data=robot), "pad_contact": pad}
    )
    torch.testing.assert_close(rewards.soft_joint_limits(env), torch.tensor([0.18, 0.5]))
    cost = rewards.invalid_support(env)
    assert cost[0] == 0 and cost[1] > 0.9


@pytest.mark.parametrize("hand", ["right", "left"])
def test_nominal_flat_pose_has_valid_support_and_holds_without_policy_actions(hand):
    from thing_learns_to_walk.playback import play_env_cfg

    cfg = play_env_cfg(load_env_cfg("WujiHand2-Flat", play=True), hand)
    cfg.scene.num_envs = 1
    cfg.commands["twist"].debug_vis = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        for _ in range(100):
            obs, reward, done, timeout, _ = env.step(torch.zeros(1, 20))
            assert not done.any() and not timeout.any()
            assert torch.isfinite(reward).all() and torch.isfinite(obs["critic"]).all()
        pad = env.scene["pad_contact"]
        assert pad.qualified.all()
        assert not (pad.invalid_force > 0.05).any()
        assert env.scene["robot"].data.joint_vel.square().mean().sqrt() < 0.01
        assert obs["actor"].shape == (1, 392) and obs["critic"].shape == (1, 295)
        assert not rewards.soft_joint_limits(env).any()
    finally:
        env.close()


def test_tip_height_shapes_only_prolonged_unloading_relative_to_each_world():
    nominal = torch.tensor([0.012, 0.01, 0.014, 0.008, 0.01])
    origins = torch.tensor([[0.0, 0, 0], [0.0, 0, 0.2]])
    pos = torch.zeros(2, 5, 3)
    pos[:, :, 2] = nominal + origins[:, 2:3]
    pos[:, 2, 2] += 0.02
    age = torch.zeros(2, 5)
    age[:, 2] = torch.tensor([0.5, 1.2])
    ref = {"root": [0, 0, 0.08], "footprint": [[0, 0, float(z) - 0.08] for z in nominal]}
    env = SimpleNamespace(
        cfg=SimpleNamespace(
            gait=rewards.GaitCfg(unloaded_timeout_s=0.6, unloaded_ramp_s=0.6),
            events={"reset": SimpleNamespace(params={"reference": ref})},
        ),
        scene=FakeScene(
            robot=SimpleNamespace(data=SimpleNamespace(site_pos_w=pos)),
            pad_contact=SimpleNamespace(unloaded_time=age),
        ),
    )
    env.scene.env_origins = origins
    asset = SimpleNamespace(name="robot", site_ids=list(range(5)))
    torch.testing.assert_close(rewards.unsupported_tip_height(env, asset), torch.tensor([0.0, 1.0]))
    pos[1, 2, 2] -= 0.01
    torch.testing.assert_close(rewards.unsupported_tip_height(env, asset), torch.tensor([0.0, 0.5]))


class FakeScene(dict):
    env_origins: torch.Tensor


def test_joint_motion_increases_damping_only_after_stop_grace(monkeypatch):
    env = SimpleNamespace(
        cfg=SimpleNamespace(gait=rewards.GaitCfg()),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_vel=torch.ones(3, 20)))},
    )
    monkeypatch.setattr(rewards, "task_state", lambda env: SimpleNamespace(stop_elapsed=torch.tensor([0, 0.4, 1])))
    torch.testing.assert_close(rewards.joint_motion(env), torch.tensor([1.0, 1.0, 6.0]))
