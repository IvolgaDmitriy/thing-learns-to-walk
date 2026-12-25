"""Stepping rewards, temporary guidance and velocity commands on the ball."""

from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.tasks.balance import mdp
from thing_learns_to_walk.tasks.balance_v3 import practice, rewards
from thing_learns_to_walk.tasks.balance_v3.env_cfg import balance_v3_env_cfg
from thing_learns_to_walk.tasks.balance_v3.evaluation import SteppingMetrics

TASK = "WujiHand2-Balance-v3"


def test_v3_schedule_preserves_stops_and_manual_commands():
    cfg = load_env_cfg(TASK)
    old = load_env_cfg("WujiHand2-Balance-v2")
    validate_interface(policy_interface(cfg), policy_interface(old))
    assert "lateral_spring" not in old.events and "finger_transfer" in old.rewards
    assert "lateral_spring" not in load_env_cfg(TASK, play=True).events
    assert cfg.randomization == old.randomization
    assert load_rl_cfg(TASK).experiment_name == "wuji_hand2_velocity_balance_v3"
    assert load_rl_cfg(TASK).max_iterations == 8000
    command = cfg.commands["twist"]
    torch.manual_seed(46)
    env = SimpleNamespace(num_envs=512, device="cpu", common_step_counter=0, cfg=cfg)
    term = command.build(env)
    term.set_command(-0.005, 0.01, 0.12, env_ids=0)
    for it, strength, maximum, yaw in [
        (499, 0, 0, 0),
        (500, 1, 0.02, 0),
        (1000, 1, 0.02, 0),
        (1250, 0.5, 0.02, 0),
        (1500, 0, 0.02, 0),
        (2125, 0, 0.06, 0),
        (3000, 0, 0.1, 0.25),
    ]:
        env.common_step_counter = it * 24
        term.reset(torch.arange(env.num_envs))
        torch.testing.assert_close(term.command[0], torch.tensor([-0.005, 0.01, 0.12]))
        assert practice.guidance(env) == pytest.approx(strength)
        sample = term.command[1:]
        assert (sample == 0).all(-1).any()
        assert sample[:, :2].norm(dim=-1).max() == pytest.approx(maximum, abs=1e-6)
        assert 0.9 * yaw <= sample[:, 2].abs().max() <= yaw
        if strength:
            assert not sample[:, 1:].any()
            assert sample[:, 0].min() == pytest.approx(-0.02)
            assert sample[:, 0].max() == pytest.approx(0.02)
        elif maximum:
            assert sample[:, 1].abs().max() > 0.01
    env.common_step_counter = 750 * 24
    cfg.randomization.mode = "fixed"
    assert practice.guidance(env) == 0


def test_spring_is_lateral_limited_and_clears_after_practice_and_partial_reset():
    cfg = balance_v3_env_cfg(4)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.common_step_counter = 750 * 24
        env.reset()
        term = env.command_manager.get_term("twist")
        term.set_command(0.02)
        term.set_command(-0.02, env_ids=1)
        term.set_command(0, env_ids=2)
        term.set_command(0, 0.02, env_ids=3)
        ball = env.scene["ball"]
        state = ball.data.default_root_state.clone()
        yaw = practice.walking_heading(env)
        forward = torch.stack((yaw.cos(), yaw.sin()), -1)
        lateral = torch.stack((-yaw.sin(), yaw.cos()), -1)
        state[:, :2] += torch.tensor([0.01, -0.04, 0.01, 0.01])[:, None] * lateral
        state[:, 7:9] = 0.08 * forward
        ball.write_root_state_to_sim(state)
        env.sim.forward()
        env.event_manager.apply(mode="step", dt=env.step_dt)
        wrench = ball.data.body_external_wrench[:, 0]
        torch.testing.assert_close(wrench[:, :2], torch.tensor([-0.35, 0.75, 0.0, 0.0])[:, None] * lateral)
        assert not wrench[:, 2:].any()
        torch.testing.assert_close((wrench[:, :2] * forward).sum(-1), torch.zeros(4))
        env.reset(env_ids=torch.tensor([0]))
        assert not ball.data.body_external_wrench[0].any()
        torch.testing.assert_close(ball.data.body_external_wrench[1, 0], wrench[1])
        env.common_step_counter = 1500 * 24
        env.event_manager.apply(mode="step", dt=env.step_dt)
        assert not ball.data.body_external_wrench.any()
        env.reset()
        metrics = SteppingMetrics(env)
        for _ in range(6):
            obs, reward, terminated, truncated, _ = env.step(torch.zeros(4, 20))
            assert torch.isfinite(reward).all() and obs["actor"].shape == (4, 1104)
            assert not ball.data.body_external_wrench.any()
            metrics.update(env, ~(terminated | truncated), term.command)
        assert not metrics.returns.any()
        assert metrics.summary(slice(None))["alternating_support_fraction_by_env"] == [0] * 4
    finally:
        env.close()


def _scene(monkeypatch, n=4):
    cfg = load_env_cfg(TASK)
    cmd = torch.zeros(n, 3)
    cmd[:, 0] = 0.02
    sensor = SimpleNamespace(found=torch.ones(n, 5), force=torch.ones(n, 5, 3), current_contact_time=torch.ones(n, 5))
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        common_step_counter=750 * 24,
        step_dt=0.02,
        cfg=cfg,
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
        scene={"finger_contact": SimpleNamespace(data=sensor)},
        reset_terminated=torch.zeros(n, dtype=torch.bool),
    )
    tip = torch.zeros(n, 5, 3)
    velocity = torch.zeros_like(tip)
    ball = torch.zeros(n, 2)
    offset = torch.zeros(n)
    monkeypatch.setattr(mdp, "lateral_offset", lambda env: offset)
    monkeypatch.setattr(mdp, "ball_velocity", lambda env: ball)
    monkeypatch.setattr(mdp, "floor_slip", lambda env: torch.zeros(n))
    monkeypatch.setattr(rewards, "tip_kinematics", lambda *args: (tip, velocity))
    return env, cmd, sensor, tip, velocity, ball, offset


def test_loaded_stroke_is_signed_and_stall_requires_sustained_stationary_support(monkeypatch):
    env, cmd, sensor, _, velocity, ball, _ = _scene(monkeypatch)
    cmd[1, 0] *= -1
    cmd[3] = 0
    velocity[:, :, 0] = 0.02
    sensor.force[2, :4] = 0
    torch.testing.assert_close(rewards.loaded_stroke(env, None, None), torch.tensor([1.0, -1.0, 0.0, 0.0]))
    penalty = rewards.StaticSupport(None, env)
    ball[1, 0] = -0.02
    sensor.current_contact_time[2, :3] = 0
    for _ in range(29):
        assert not penalty(env).any()
    for _ in range(23):
        cost = penalty(env)
    torch.testing.assert_close(cost, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    penalty.reset(torch.tensor([0]))
    assert not penalty(env).any()


def test_alternation_requires_distinct_loaded_returns_and_expires(monkeypatch):
    env, cmd, contact, tip, _, ball, offset = _scene(monkeypatch)
    cycles = rewards.FingerCycles(None, env)

    def tick(n):
        for _ in range(n):
            result = cycles(env, None, None)
        return result

    def swing(finger):
        contact.found[:, finger] = 0
        contact.force[:, finger] = 0
        tip[:, finger, 0] -= 0.004
        tick(3)
        contact.found[:, finger] = 1
        contact.force[:, finger] = 1
        return tick(2)

    tick(2)
    assert not swing(1).any()
    assert not swing(1).any()
    assert (cycles.recent_count == 1).all()
    cycles.reset(env_ids=torch.tensor([1]))
    cmd[2, 0] = 0
    offset[3] = 0.035
    tick(2)
    torch.testing.assert_close(swing(2), torch.tensor([0.6, 0.0, 0.0, 0.0]))
    assert cycles.recent_count.tolist() == [2, 1, 0, 1]
    env.common_step_counter = 1500 * 24
    assert not tick(1).any()
    ball[:, 0] = 0.02
    torch.testing.assert_close(tick(1), torch.tensor([0.6, 0.0, 0.0, 0.0]))
    assert not tick(55).any()
    assert not cycles.recent_count.any()


def test_free_ball_removes_drive_credit_for_rocking_slipping_and_loss_of_balance(monkeypatch):
    env, _, _, _, velocity, ball, offset = _scene(monkeypatch)
    env.common_step_counter = 1500 * 24
    velocity[:, :, 0] = 0.02
    ball[1:, 0] = 0.02
    offset[2] = 0.035
    monkeypatch.setattr(mdp, "floor_slip", lambda env: torch.tensor([0.0, 0.0, 0.0, 0.02]))
    torch.testing.assert_close(rewards.loaded_stroke(env, None, None), torch.tensor([0.0, 1.0, 0.0, 0.0]))
    monkeypatch.setattr(rewards.RollingProgress, "__call__", lambda self, env: torch.ones(4))
    progress = rewards.SupportedProgress(None, env)
    env.reset_terminated[1] = True
    torch.testing.assert_close(progress(env), torch.tensor([1.0, 0.0, 0.0, 1.0]))


def test_simultaneous_returns_and_short_flights_do_not_earn_alternation(monkeypatch):
    env, _, contact, tip, _, _, _ = _scene(monkeypatch)
    cycles = rewards.FingerCycles(None, env)
    for _ in range(2):
        cycles(env, None, None)
    contact.found[:, :2] = 0
    contact.force[:, :2] = 0
    tip[:, :2, 0] = -0.005
    tip[2, :2, 0] = 0.005
    for _ in range(2):
        cycles(env, None, None)
    contact.found[1, :2] = 1
    cycles(env, None, None)
    contact.found[:, :2] = 1
    contact.force[:, :2] = 1
    contact.force[3, :2] = 0
    for _ in range(2):
        assert not cycles(env, None, None).any()
    assert cycles.recent_count.tolist() == [2, 0, 0, 0]
    assert not cycles.alternating.any()
