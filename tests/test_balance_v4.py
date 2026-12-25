"""Check recurrent observations, curriculum transitions and unassisted playback."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.common.schedule import randomization_state
from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.runner import HandOnPolicyRunner
from thing_learns_to_walk.tasks.balance_v3.evaluation import SteppingMetrics
from thing_learns_to_walk.tasks.balance_v4 import curriculum, physics
from thing_learns_to_walk.tasks.balance_v4.curriculum import FREE, MOVE, STAGES, XY, practice
from thing_learns_to_walk.tasks.balance_v4.env_cfg import balance_v4_env_cfg

TASK = "WujiHand2-Balance-v4"


def test_recurrent_actor_takes_one_frame_and_excludes_support():
    train, play = load_env_cfg(TASK), load_env_cfg(TASK, play=True)
    agent = load_rl_cfg(TASK)
    assert (agent.actor.class_name, agent.actor.rnn_type) == ("RNNModel", "lstm")
    assert (agent.actor.rnn_num_layers, agent.actor.rnn_hidden_dim) == (1, 256)
    assert agent.critic.rnn_type is None
    assert agent.num_steps_per_env == 24 and agent.max_iterations == 8000
    assert train.observations["actor"].history_length == 1
    assert agent.obs_groups == {"actor": ("actor",), "critic": ("critic", "actor")}
    assert "assistance" in train.observations["critic"].terms
    assert "assistance" not in train.observations["actor"].terms
    assert "finger_cycles" not in train.rewards
    assert not ({"stabilize", "push"} & play.events.keys())
    assert not play.curriculum
    with pytest.raises(ValueError, match="history_length"):
        validate_interface(policy_interface(train), policy_interface(load_env_cfg("WujiHand2-Balance-v3")))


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
    return env, cfg.commands["twist"].build(env)


def test_stage_commands_preserve_stops_and_ignore_iteration_number():
    torch.manual_seed(7)
    env, term = command(1024)
    ids = torch.arange(env.num_envs)
    term.set_command(-0.02, 0.02, 0.1, env_ids=0)
    env.common_step_counter = 8000 * 24
    for level in (0, MOVE - 1, MOVE, FREE, XY, XY + 1, XY + 2, len(STAGES) - 1):
        term.stage[:] = level
        term.reset(ids)
        torch.testing.assert_close(term.command[0], torch.tensor([-0.02, 0.02, 0.1]))
        commands = term.command[1:]
        _, speed, turn, _ = STAGES[level]
        assert (commands == 0).all(-1).any()
        assert 0.98 * turn <= commands[:, 2].abs().max() <= turn
        norm = commands[:, :2].norm(dim=-1)
        assert 0.98 * speed <= norm.max() <= speed + 1e-6
        if level < XY:
            assert not commands[:, 1:].any()
            assert (term.time_left[1:] > env.cfg.episode_length_s).all()
        else:
            assert commands[:, 1].abs().max() > 0.015
        if level >= MOVE:
            assert commands[:, 0].min() < 0 < commands[:, 0].max()
            assert norm[norm > 0].min() > 0.01999


def test_progress_is_per_world_and_requires_confirmed_directed_motion():
    env, term = command(8)
    term.stage.fill_(MOVE)
    term.stage[0] = MOVE - 1
    # Hold, supported progress, idle, wrong way, large drift, late lunge, stop, partial reset.
    step = torch.tensor([0.0, 0.00025, 0, -0.0004, 0.0003, 0, 0, 0.0003])
    drift = torch.zeros(8)
    drift[4] = 0.00025
    speed = torch.full((8,), 0.02)
    speed[6] = 0
    for i in range(350):
        env.common_step_counter += 1
        if i >= 300:
            step[5] = 0.003
        term.record(step, drift, speed)
    term.advance(torch.arange(7), torch.tensor([False] * 5 + [True, False]))
    assert term.stage.tolist() == [MOVE, MOVE + 1] + [MOVE] * 6
    assert not term.history[:, :7].any() and term.steps[7] == 350
    assert not term.travel[:7].any()
    term.steps[:4] = torch.tensor([0, 74, 75, 299])
    term.advance(torch.arange(4), torch.tensor([True, True, True, False]))
    assert term.stage[:4].tolist() == [MOVE] * 4


def test_straight_trial_counts_roll_once_and_excludes_slip_and_unsupported_motion(monkeypatch):
    env, term = command(5)
    term.stage.fill_(MOVE)
    term.set_command(0.02)
    term.set_command(-0.02, env_ids=1)
    position = torch.zeros(5, 3)
    env.scene = {"ball": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=position))}
    env.reset_terminated = torch.zeros(5, dtype=torch.bool)
    monkeypatch.setattr(curriculum, "walking_heading", lambda env: torch.zeros(5))
    monkeypatch.setattr(curriculum.mdp, "lateral_offset", lambda env: torch.zeros(5))
    monkeypatch.setattr(curriculum.mdp, "floor_slip", lambda env: torch.tensor([0.0, 0, 0, 0.02, 0]))
    monkeypatch.setattr(curriculum.mdp, "loaded_tips", lambda env: torch.tensor([3, 3, 3, 3, 1]))
    position[:, 0] = torch.tensor([1, -1, -1, 1, 1]) * 0.0004
    expected = torch.tensor([0.0004, 0.0004, -0.0004, 0.0, 0.0])
    for _ in range(2):
        torch.testing.assert_close(term.measure()[0], expected)
    torch.testing.assert_close(term.travel[:, 0], expected)
    assert (term.steps == 1).all()


def test_training_wrenches_and_partial_reset():
    cfg = balance_v4_env_cfg(4)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        term = practice(env)
        term.stage[:] = torch.tensor([0, MOVE, FREE, XY])
        env.reset()
        obs, *_ = env.step(torch.zeros(4, 20))
        assert obs["actor"].shape == (4, 69)
        torch.testing.assert_close(obs["critic"][:, -1], torch.tensor([1.0, 0.5, 0, 0]))
        assert (term.steps == 1).all()
        ball, robot = env.scene["ball"], env.scene["robot"]
        state = ball.data.default_root_state.clone()
        state[:, :3] += env.scene.env_origins
        state[:, :2] += 0.02 * term.axis + 0.01 * torch.stack((-term.axis[:, 1], term.axis[:, 0]), dim=-1)
        state[:, 10] = 0.25
        ball.write_root_state_to_sim(state)
        env.sim.forward()
        physics.stabilize(env, None)
        for entity in (ball, robot):
            wrench = entity.data.body_external_wrench
            assert not wrench[2:].any() and not wrench[:, 1:].any()
            assert not wrench[:, 0, 2].any()
            assert wrench[1, 0, :2].norm() > 0.01
            assert abs(wrench[1, 0, :2] @ term.axis[1]) < 1e-5
        assert ball.data.body_external_wrench[0, 0, 3] < 0
        env.reset(env_ids=torch.tensor([0]))
        for entity in (ball, robot):
            assert not entity.data.body_external_wrench[0].any()
            assert entity.data.body_external_wrench[1].any()
        cfg.randomization.mode = "fixed"
        physics.stabilize(env, None)
        assert not ball.data.body_external_wrench.any()
        assert not robot.data.body_external_wrench.any()
        cfg.randomization.mode = "curriculum"
        term.steps.fill_(100)
        before = robot.data.root_link_vel_w.clone()
        physics.push(env, torch.arange(4))
        env.sim.forward()
        diff = robot.data.root_link_vel_w - before
        torch.testing.assert_close(diff[:3], torch.zeros_like(diff[:3]))
        assert 0 < diff[3, :2].abs().max() <= 0.03501
        torch.testing.assert_close(diff[3, 2:], torch.zeros_like(diff[3, 2:]), atol=1e-6, rtol=0)
    finally:
        env.close()


def test_adaptive_dynamics_per_world_and_full_resume(tmp_path):
    cfg = balance_v4_env_cfg(48)
    cfg.randomization.nominal_fraction = 0
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=1.0)
        runner = HandOnPolicyRunner(wrapper, asdict(load_rl_cfg(TASK)))
        term = practice(env)
        stages = torch.tensor([0, len(STAGES) - 2, len(STAGES) - 1]).repeat_interleave(16)
        term.stage.copy_(stages)
        path = str(tmp_path / "model.pt")
        runner.save(path)
        term.stage.zero_()
        runner.load(path)
        torch.testing.assert_close(term.stage, stages)
        assert not term.steps.any()
        robot, model = env.scene["robot"], env.sim.model
        palm = robot.indexing.root_body_id
        geoms = robot.indexing.geom_ids[robot.find_geoms("right_finger[1-5]_link4_col")[0]]
        for i, (mass, width, gain, low, high) in enumerate(
            [(0.02, 0.003, 0.03, 0.8, 1.2), (0.05, 0.01, 0.10, 0.5, 1.5), (0.2, 0.025, 0.22, 0.25, 1.8)]
        ):
            ids = slice(i * 16, (i + 1) * 16)
            total = model.body_mass[ids][:, robot.indexing.body_ids].sum(-1)
            assert mass * 0.4 < (total / 0.868 - 1).abs().max() <= mass + 1e-6
            delta = model.body_ipos[ids, palm] - env.sim.get_default_field("body_ipos")[palm]
            assert width * 0.7 < delta.abs().max() <= width + 1e-7
            kp = model.actuator_gainprm[ids, :, 0]
            assert gain * 0.85 < (kp - 1).abs().max() <= gain + 1e-6
            mu = model.geom_friction[ids][:, geoms, 0]
            assert low <= mu.min() < mu.max() <= high
        cfg.randomization.nominal_fraction = 1
        env.reset(env_ids=torch.tensor([47]))
        assert randomization_state(env).levels[-1] == 0
        torch.testing.assert_close(model.body_mass[-1], env.sim.get_default_field("body_mass"))
        torch.testing.assert_close(model.actuator_gainprm[-1], env.sim.get_default_field("actuator_gainprm"))
    finally:
        env.close()


def test_fixed_evaluation_keeps_free_ball_and_measures_returns():
    cfg = balance_v4_env_cfg(4)
    cfg.randomization.mode = "fixed"
    cfg.randomization.nominal_fraction = 0.0
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        term = practice(env)
        term.set_command(0.02)
        metrics = SteppingMetrics(env)
        for _ in range(4):
            obs, _, done, timeout, _ = env.step(torch.zeros(4, 20))
            metrics.update(env, ~(done | timeout), term.command)
            assert not obs["critic"][:, -1].any()
            assert not env.scene["ball"].data.body_external_wrench.any()
            assert not env.scene["robot"].data.body_external_wrench.any()
        assert not metrics.returns.any() and (randomization_state(env).levels == 1).all()
        assert not term.steps.any()
    finally:
        env.close()
