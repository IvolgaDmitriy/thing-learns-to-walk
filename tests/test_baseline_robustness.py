"""Baseline's mild IMU curriculum and physical palm randomization."""

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply

from thing_learns_to_walk.common import observations
from thing_learns_to_walk.common.schedule import randomization_state
from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec


def imu_environment(monkeypatch):
    cfg = load_env_cfg("WujiHand2-Baseline")
    env = SimpleNamespace(cfg=cfg, num_envs=512, device="cpu", common_step_counter=0)
    offset = torch.tensor(cfg.stance_frame_offset).expand(env.num_envs, 4)
    gravity = quat_apply(offset, torch.tensor([0.0, 0.0, -1.0]).expand(env.num_envs, 3))
    omega = torch.zeros_like(gravity)
    monkeypatch.setattr(observations.mdp, "projected_gravity", lambda _: gravity)
    monkeypatch.setattr(observations.mdp, "base_ang_vel", lambda _: omega)
    state = randomization_state(env)
    state.sample(torch.arange(env.num_envs))
    return env, state, gravity, omega


def test_baseline_gyro_noise_and_held_bias_cover_both_training_stages(monkeypatch):
    env, state, _, _ = imu_environment(monkeypatch)
    assert env.cfg.imu.enabled and not state.levels.any()
    assert state.gyro_bias.abs().max() <= 0.002
    before = state.gyro_bias.clone()
    for step, amplitude in ((0, 0.002), (191_999, 0.002), (192_000, 0.005)):
        env.common_step_counter = step
        first = observations.angular_velocity_with_bias(env) - state.gyro_bias
        second = observations.angular_velocity_with_bias(env) - state.gyro_bias
        assert first.abs().max() <= amplitude + 1e-8
        assert first.abs().max() > 0.95 * amplitude
        assert not torch.equal(first, second)
        assert first.std().item() == pytest.approx(amplitude / math.sqrt(3), rel=0.12)
        torch.testing.assert_close(state.gyro_bias, before, atol=0, rtol=0)
    # Crossing the boundary updates noise immediately, held bias on the next reset.
    state.sample(torch.tensor([0, 1]))
    assert state.gyro_bias[:2].abs().max() <= 0.005
    torch.testing.assert_close(state.gyro_bias[2:], before[2:], atol=0, rtol=0)
    state.sample(torch.arange(env.num_envs))
    assert state.gyro_bias.abs().max() > 0.002


def test_gravity_bias_is_a_held_rotation_and_noise_preserves_unit_length(monkeypatch):
    env, state, clean, _ = imu_environment(monkeypatch)
    assert env.cfg.imu.gravity_noise_deg == env.cfg.imu.gravity_bias_deg == 0.25
    env.cfg.imu.gravity_noise_deg = 0
    first = observations.gravity_with_bias(env)
    assert not torch.equal(first, clean)
    for _ in range(8):
        torch.testing.assert_close(observations.gravity_with_bias(env), first, atol=0, rtol=0)
    held = state.gravity_bias_quat.clone()
    env.cfg.imu.gravity_noise_deg = 0.25
    for _ in range(8):
        value = observations.gravity_with_bias(env)
        torch.testing.assert_close(value.norm(dim=-1), torch.ones(env.num_envs), atol=2e-7, rtol=0)
        angle = torch.atan2(torch.cross(value, clean, dim=-1).norm(dim=-1), (value * clean).sum(-1))
        assert angle.max() <= 2 * math.sqrt(2) * math.radians(0.25) + 1e-6
        assert not torch.equal(value, first)
        torch.testing.assert_close(state.gravity_bias_quat, held, atol=0, rtol=0)


def test_clean_critic_and_playback_are_not_corrupted(monkeypatch):
    env, state, gravity, omega = imu_environment(monkeypatch)
    cfg = env.cfg
    assert cfg.observations["critic"].terms["gravity"].func is observations.gravity_with_bias.nominal_observation
    assert (
        cfg.observations["critic"].terms["angular_velocity"].func
        is observations.angular_velocity_with_bias.nominal_observation
    )
    for disable in ("corruption", "mode"):
        cfg.observations["actor"].enable_corruption = disable != "corruption"
        cfg.randomization.mode = "off" if disable == "mode" else "curriculum"
        torch.testing.assert_close(observations.gravity_with_bias(env), gravity, atol=0, rtol=0)
        torch.testing.assert_close(observations.angular_velocity_with_bias(env), omega, atol=0, rtol=0)
    play = load_env_cfg("WujiHand2-Baseline", play=True)
    assert not play.imu.enabled and play.randomization.mode == "off"
    assert set(play.events) == {"reset"}
    assert state.gyro_bias.any()


def test_palm_mass_and_com_are_nominal_before_8k_and_bounded_afterward():
    cfg = load_env_cfg("WujiHand2-Baseline")
    event = cfg.events["palm_inertia"]
    assert event.params["mass_range"] == (0.95, 1.05)
    assert event.params["com_range"] == (-0.0025, 0.0025)
    model = floating_hand_spec().compile()
    fields = ("body_mass", "body_ipos", "body_inertia")
    defaults = {name: torch.tensor(getattr(model, name).copy(), dtype=torch.float32) for name in fields}
    values = {name: value[None].repeat(128, *([1] * value.ndim)) for name, value in defaults.items()}
    env = SimpleNamespace(
        num_envs=128,
        device="cpu",
        cfg=cfg,
        common_step_counter=0,
        scene={"robot": SimpleNamespace(indexing=SimpleNamespace(body_ids=torch.arange(model.nbody)))},
        sim=SimpleNamespace(model=SimpleNamespace(**values), get_default_field=defaults.__getitem__),
    )
    palm = model.body("right_palm_link").id
    event.params["asset_cfg"].body_ids = [palm]
    ids = torch.arange(env.num_envs)
    state = randomization_state(env)
    for step in (0, 191_999):
        env.common_step_counter = step
        state.sample(ids)
        event.func(env, ids, **event.params)
        for name in fields:
            torch.testing.assert_close(values[name], defaults[name][None].expand_as(values[name]), atol=0, rtol=0)
    env.common_step_counter = 192_000
    state.sample(ids)
    for _ in range(10):
        event.func(env, ids, **event.params)
        scale = values["body_mass"][:, palm] / defaults["body_mass"][palm]
        assert scale.min() >= 0.95 and scale.max() <= 1.05
        assert (scale < 1).any() and (scale > 1).any()
        delta = values["body_ipos"][:, palm] - defaults["body_ipos"][palm]
        assert delta.abs().max() <= 0.0025 + 1e-8
        torch.testing.assert_close(values["body_inertia"][:, palm], defaults["body_inertia"][palm] * scale[:, None])
        torch.testing.assert_close(
            values["body_mass"][:, palm + 1 :],
            defaults["body_mass"][None, palm + 1 :].expand_as(values["body_mass"][:, palm + 1 :]),
        )
    env.common_step_counter = 0
    state.sample(ids)
    event.func(env, ids, **event.params)
    for name in fields:
        torch.testing.assert_close(values[name], defaults[name][None].expand_as(values[name]), atol=0, rtol=0)
