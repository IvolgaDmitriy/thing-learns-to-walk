"""Directional curriculum, yaw control and checkpoint continuity on the basketball."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.runner import HandOnPolicyRunner
from thing_learns_to_walk.tasks.balance_v4.curriculum import FREE, MOVE, STAGES, XY, practice
from thing_learns_to_walk.tasks.balance_v5 import rewards
from thing_learns_to_walk.tasks.balance_v5.env_cfg import balance_v5_env_cfg

TASK = "WujiHand2-Balance-v5"


def command(n):
    cfg = load_env_cfg(TASK)
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        common_step_counter=0,
        step_dt=0.02,
        cfg=cfg,
        scene=SimpleNamespace(env_origins=torch.zeros(n, 3)),
    )
    term = cfg.commands["twist"].build(env)
    env.command_manager = SimpleNamespace(get_term=lambda name: term)
    return env, term


def test_v5_keeps_recurrent_interface_and_free_playback():
    v4 = load_env_cfg("WujiHand2-Balance-v4")
    cfg = load_env_cfg(TASK)
    play = load_env_cfg(TASK, play=True)
    validate_interface(policy_interface(cfg), policy_interface(v4))
    assert "finger_cycles" not in v4.rewards
    assert {"heading_drift", "finger_cycles", "static_support"} <= cfg.rewards.keys()
    assert not play.curriculum and not {"push", "stabilize"} & play.events.keys()
    assert load_rl_cfg(TASK).experiment_name == "wuji_hand2_velocity_balance_v5"
    assert load_rl_cfg(TASK).actor == load_rl_cfg("WujiHand2-Balance-v4").actor


def test_direction_credits_are_independent_scoped_to_stage_and_require_controlled_roll():
    _, term = command(8)
    ids = torch.arange(8)
    term.stage.fill_(MOVE)
    term.stage[0] = MOVE - 1
    term.reset(ids)
    term.command[:, 0] = torch.tensor([0, 0.02, -0.02, 0.02, 0.02, 0.02, 0.02, 0])
    term.steps.fill_(350)
    term.travel[:] = torch.tensor([0.10, 0.0, 0.14])
    term.peak_error[3] = 0.4
    term.travel[4, 1] = 0.05
    term.travel[5, 0] = -0.10
    # World 6 lunges in the last second of a fall. World 7 is stopped.
    term.advance(ids, ids == 6)
    assert (term.stage == MOVE).all()
    assert term.passed.nonzero().tolist() == [[1, 0], [2, 1]]
    assert not term.history.any()
    term.reset(ids)
    term.steps.fill_(300)
    term.travel[:] = torch.tensor([0.06, 0.038, 0.12])
    term.command[1:3, 0] = 0.02
    term.advance(ids[1:3], torch.zeros(2, dtype=torch.bool))
    assert term.stage.tolist() == [MOVE, MOVE, MOVE + 1, MOVE, MOVE, MOVE, MOVE, MOVE]
    assert term.passed.nonzero().tolist() == [[1, 0]]
    assert term.steps[4] == 300
    term.steps[1] = 12
    term.advance(ids[1:2], torch.tensor([True]))
    assert term.stage[1] == MOVE - 1 and not term.passed.any()


def test_xy_requires_both_signs_and_a_separate_changing_command_trial():
    _, term = command(2)
    ids = torch.arange(2)
    term.stage.fill_(XY)
    for vx, count in [(0.02, 1), (-0.02, 1), (0.02, 2)]:
        term.reset(ids)
        term.command_counter[:] = count
        term.command[:] = torch.tensor([vx, 0, 0])
        term.steps.fill_(400)
        term.travel[:] = torch.tensor([0.10, 0.0, 0.16])
        assert (term.stage == XY).all()
        term.advance(ids, torch.zeros(2, dtype=torch.bool))
    assert (term.stage == XY + 1).all()
    assert not term.passed.any()


def test_sampling_bias_never_overrides_manual_commands_stops_or_mixed_trials():
    torch.manual_seed(48)
    env, term = command(2048)
    ids = torch.arange(env.num_envs)
    term.set_command(-0.08, 0.01, 0.1, env_ids=0)
    term.stage.fill_(FREE)
    for sign in [0, 1]:
        term.passed.zero_()
        term.passed[:, sign] = True
        term.reset(ids)
        torch.testing.assert_close(term.command[0], torch.tensor([-0.08, 0.01, 0.1]))
        vx = term.command[1:, 0]
        assert (vx == 0).any() and not term.command[1:, 1:].any()
        assert 0.74 < ((vx[vx != 0] > 0) == bool(sign)).float().mean() < 0.86
        assert (term.time_left > env.cfg.episode_length_s).all()
    term.stage.fill_(len(STAGES) - 1)
    term.reset(ids)
    straight = term.time_left[1:] > env.cfg.episode_length_s
    assert 0.25 < straight.float().mean() < 0.45
    trials = term.command[1:][straight]
    assert not trials[:, 1:].any() and (trials[:, 0].abs() <= 0.04).all()
    assert (term.command[:, 2] != 0).any()
    term._resample(ids[1:])
    assert (term.time_left[1:] <= 7).all()


def test_initial_heading_is_fixed_only_during_unrequested_rotation():
    env, term = command(4)
    term.stage.fill_(XY)
    term.reset(torch.arange(4))
    term.command[:] = torch.tensor([[0.02, 0, 0], [0, 0.02, 0], [0.02, 0, 0.1], [0, 0, 0]])
    first = torch.tensor([[1.0, 0.0]]).expand(4, 2)
    second = torch.tensor([[0.0, 1.0]]).expand(4, 2)
    term._progress_frame(first)
    frame = term._progress_frame(second)
    torch.testing.assert_close(frame[:2], first[:2])
    torch.testing.assert_close(frame[2:], second[2:])
    torch.testing.assert_close(term.heading_error, torch.tensor([torch.pi / 2, torch.pi / 2, 0, 0]))
    term.command[1, 1] = -0.02
    term._progress_frame(second)
    assert term.heading_error[1] == 0 and term.peak_error[1] > 1
    term.reset(torch.tensor([1]))
    assert term.peak_error[0] > 1 and term.peak_error[1] == 0
    assert env.cfg.commands["twist"].max_heading_error < 1


def test_forward_return_bonus_requires_rolling_support_and_alignment(monkeypatch):
    env, term = command(5)
    cycles = rewards.ForwardReturns(None, env)
    cycles.alternating.fill_(1)
    direction = torch.tensor([[1.0, 0.0]]).repeat(5, 1)
    direction[1, 0] = -1
    speed = torch.full((5,), 0.02)
    supported = torch.ones(5)
    air = torch.zeros(5, 5, dtype=torch.bool)
    monkeypatch.setattr(cycles, "update", lambda *args: (direction, speed, supported, air, air, cycles.reach))
    signed = speed * env.step_dt
    signed[2] = 0
    stable = torch.tensor([True, True, True, False, True])
    term.heading_error[4] = 0.5
    monkeypatch.setattr(term, "measure", lambda: (signed, speed, stable))
    torch.testing.assert_close(cycles(env, None, None), torch.tensor([1.0, 0, 0, 0, 0]))
    assert rewards.heading_drift(env)[4] > 0.9
    assert not rewards.heading_drift(env)[:4].any()


def test_full_resume_preserves_partial_passes_and_rejects_missing_state(tmp_path):
    env = ManagerBasedRlEnv(balance_v5_env_cfg(4), device="cpu")
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=1.0)
        runner = HandOnPolicyRunner(wrapper, asdict(load_rl_cfg(TASK)))
        term = practice(env)
        stages = torch.tensor([0, MOVE, FREE, XY])
        term.stage.copy_(stages)
        term.passed[1, 0] = term.passed[2, 1] = term.passed[3, 2] = True
        passed = term.passed.clone()
        path = str(tmp_path / "model.pt")
        runner.save(path)
        term.passed.zero_()
        term.stage.zero_()
        runner.load(path)
        torch.testing.assert_close(term.stage, stages)
        torch.testing.assert_close(term.passed, passed)
        obs, reward, *_ = env.step(torch.zeros(4, 20))
        assert torch.isfinite(reward).all() and obs["actor"].shape == (4, 69)
        assert not env.scene["ball"].data.body_external_wrench[2:].any()
        cp = torch.load(path, weights_only=False)
        del cp["infos"]["balance_passes"]
        torch.save(cp, path)
        with pytest.raises(ValueError, match="directional results"):
            runner.load(path)
    finally:
        env.close()
