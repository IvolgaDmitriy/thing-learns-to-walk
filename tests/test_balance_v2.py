"""Static equilibrium, randomized resets and command-relative transfer rewards."""

from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.tasks.balance import mdp
from thing_learns_to_walk.tasks.balance_v2 import rewards
from thing_learns_to_walk.tasks.balance_v2.env_cfg import balance_v2_env_cfg

TASK = "WujiHand2-Balance-v2"


def test_v2_schedule_held_commands_and_separate_checkpoint():
    cfg = load_env_cfg(TASK)
    runner = load_rl_cfg(TASK)
    assert runner.num_steps_per_env == 24 and runner.max_iterations == 8000
    assert runner.experiment_name == "wuji_hand2_velocity_balance_v2"
    assert cfg.randomization == load_env_cfg("WujiHand2-OK").randomization
    assert [cfg.randomization.level(i * 24) for i in (0, 3000, 3500, 4000, 7999)] == [0, 0, 0.5, 1, 1]
    assert list(cfg.events) == [
        "randomization_state",
        "palm_inertia",
        "contact_friction",
        "motor_gains",
        "motor_effort",
        "basketball",
        "reset",
    ]
    assert cfg.imu.enabled
    assert "finger_transfer" not in load_env_cfg("WujiHand2-Balance").rewards
    with pytest.raises(ValueError):
        validate_interface(policy_interface(cfg), policy_interface(load_env_cfg("WujiHand2-Balance")))

    torch.manual_seed(42)
    env = SimpleNamespace(num_envs=512, device="cpu", common_step_counter=0, cfg=cfg)
    term = cfg.commands["twist"].build(env)
    term.set_command(-0.005, 0.0, 0.1, env_ids=0)
    for step, vmax, yaw, strength in [
        (500, 0, 0, 0),
        (750, 0.03, 0, 0.5),
        (1500, 0.06, 0, 1),
        (2500, 0.10, 0.125, 1),
        (3000, 0.10, 0.25, 1),
    ]:
        env.common_step_counter = step * 24
        term.reset(torch.arange(env.num_envs))
        torch.testing.assert_close(term.command[0], torch.tensor([-0.005, 0.0, 0.1]))
        speed = term.command[1:, :2].norm(dim=-1)
        assert speed.max().item() == pytest.approx(vmax, abs=1e-6)
        assert ((speed == 0) | (speed >= 0.019999)).all() and (speed == 0).any()
        assert 0.9 * yaw <= term.command[1:, 2].abs().max() <= yaw
        assert rewards._strength(env) == pytest.approx(strength)


@pytest.mark.parametrize("side", ["right", "left"])
def test_equilibrium_with_measured_hand(side):
    cfg = play_env_cfg(balance_v2_env_cfg(2, play=True), side)
    cfg.auto_reset = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        assert "dorsal_payload" not in robot.body_names
        assert env.sim.model.body_mass[0, robot.indexing.body_ids].sum() == pytest.approx(0.868)
        assert mdp.lateral_offset(env).max() < 0.0001
        assert obs["actor"].shape == (2, 1104) and obs["critic"].shape == (2, 279)
        for _ in range(12):
            _, reward, terminated, truncated, _ = env.step(torch.zeros(2, 20))
            assert torch.isfinite(reward).all() and not (terminated | truncated).any()
        assert mdp.loaded_tips(env).min() >= 4
        assert mdp.lateral_offset(env).max() < 0.003
        torch.testing.assert_close(rewards.track_velocity(env), mdp.track_velocity(env))
        env.command_manager.get_term("twist").set_command(0.02)
        assert (rewards.track_velocity(env) < mdp.track_velocity(env)).all()
    finally:
        env.close()


def test_v2_randomizes_whole_hand_and_ball_then_restores_one_world():
    cfg = balance_v2_env_cfg(16)
    cfg.randomization.mode = "fixed"
    cfg.randomization.nominal_fraction = 0.0
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        robot = env.scene["robot"]
        model = env.sim.model
        default = env.sim.get_default_field
        bodies = robot.indexing.body_ids
        palm = robot.indexing.root_body_id
        mount = bodies[robot.find_bodies("right_mount")[0][0]]
        finger = bodies[robot.find_bodies("right_finger1_link4")[0][0]]
        mass = model.body_mass[:, bodies].sum(-1)
        assert 0.868 * 0.8 <= mass.min() < mass.max() <= 0.868 * 1.2
        torch.testing.assert_close(model.body_mass[:, mount], torch.full_like(mass, 0.069))
        for body, width in ((palm, 0.025), (finger, 0.005)):
            delta = model.body_ipos[:, body] - default("body_ipos")[body]
            assert 0 < delta.abs().max() <= width + 1e-7
            scale = model.body_mass[:, body] / default("body_mass")[body]
            torch.testing.assert_close(model.body_inertia[:, body], default("body_inertia")[body] * scale[:, None])
        tips = robot.indexing.geom_ids[robot.find_geoms("right_finger[1-5]_link4_col")[0]]
        friction = model.geom_friction[:, tips, 0]
        assert 0.25 <= friction.min() < friction.max() <= 1.8
        assert (friction[:, 0] != friction[:, 1]).any()
        tc = model.geom_solref[:, tips, 0]
        assert 0.008 <= tc.min() < tc.max() <= 0.025
        ball_mass, floor_mu = mdp.ball_dynamics(env).unbind(-1)
        assert 0.580 <= ball_mass.min() < ball_mass.max() <= 0.620
        assert 0.5 <= floor_mu.min() < floor_mu.max() <= 1.1
        fields = (
            "body_mass",
            "body_ipos",
            "body_inertia",
            "geom_friction",
            "geom_solref",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_forcerange",
        )
        saved = {k: getattr(model, k)[1:].clone() for k in fields}
        cfg.randomization.mode = "off"
        env.reset(env_ids=torch.tensor([0]))
        for k in fields:
            torch.testing.assert_close(getattr(model, k)[0], default(k), rtol=0, atol=1e-7)
            torch.testing.assert_close(getattr(model, k)[1:], saved[k], rtol=0, atol=0)
    finally:
        env.close()


def _reward_scene(monkeypatch, n=6):
    cmd = torch.zeros(n, 3)
    cmd[:, 0] = 0.04
    sensor = SimpleNamespace(found=torch.ones(n, 5), force=torch.ones(n, 5, 3))
    ball = SimpleNamespace(root_link_pos_w=torch.zeros(n, 3))
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        common_step_counter=0,
        step_dt=0.02,
        reset_terminated=torch.zeros(n, dtype=torch.bool),
        cfg=SimpleNamespace(commands={"twist": SimpleNamespace(fixed_command=(0, 0, 0))}),
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
        scene={"ball": SimpleNamespace(data=ball), "finger_contact": SimpleNamespace(data=sensor)},
    )
    yaw = torch.zeros(n)
    slip = torch.zeros(n)
    monkeypatch.setattr(rewards, "walking_heading", lambda env: yaw)
    monkeypatch.setattr(mdp, "floor_slip", lambda env: slip)
    return env, cmd, sensor, ball.root_link_pos_w, yaw, slip


def test_progress_uses_heading_rejects_sliding_and_forgets_displacement_at_resets(monkeypatch):
    env, cmd, sensor, position, yaw, slip = _reward_scene(monkeypatch)
    term = rewards.RollingProgress(None, env)
    yaw[1] = torch.pi / 2
    slip[2] = 0.04
    cmd[3, 0] = -0.04
    sensor.force[4, 1:] = 0
    env.reset_terminated[5] = True
    assert not term(env).any()
    for _ in range(10):
        env.common_step_counter += 1
        position[:, 0] += 0.04 * env.step_dt
        position[1, 0] = 0
        position[1, 1] += 0.04 * env.step_dt
        score = term(env)
    torch.testing.assert_close(score, torch.tensor([1.0, 1.0, 0.0, -1.0, 0.0, 0.0]))
    term.reset(env_ids=torch.tensor([0]))
    position[0, 0] = 10.0
    cmd[3, 0] = 0.04
    assert term(env).tolist() == pytest.approx([0.0, 0.9, 0.0, 0.0, 0.0, 0.0], abs=1e-6)


def test_transfer_requires_backward_recovery_load_and_forward_ball_travel(monkeypatch):
    env, cmd, sensor, position, _, _ = _reward_scene(monkeypatch)
    tip = torch.zeros(6, 5, 3)
    monkeypatch.setattr(rewards, "tip_kinematics", lambda *args: (tip, None))
    term = rewards.FingerTransfer(None, env)
    cmd[4, 0] = 0
    assert not term(env, None, None).any()
    sensor.found[:, 0] = 0
    sensor.force[:, 0] = 0
    for _ in range(3):
        assert not term(env, None, None).any()
    tip[:, 0, 0] = -0.012
    tip[1, 0, 0] = 0.012
    position[:, 0] = 0.005
    position[2, 0] = 0
    cmd[3, 0] = 0.05
    term.reset(env_ids=torch.tensor([5]))
    sensor.found[:, 0] = 1
    sensor.force[:, 0] = 1
    torch.testing.assert_close(term(env, None, None), torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert not term(env, None, None).any()
