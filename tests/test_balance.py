"""Physical reset, commands and policy interface on the size 7 basketball."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.hand_adapter import HandAdapter
from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.policy import policy_interface
from thing_learns_to_walk.tasks.balance import mdp
from thing_learns_to_walk.tasks.balance.ball import MASS, RADIUS, basketball_spec
from thing_learns_to_walk.tasks.balance.env_cfg import balance_env_cfg
from thing_learns_to_walk.tasks.balance.evaluation import BalanceMetrics
from thing_learns_to_walk.tasks.balance.stance import JOINTS, PRELOAD


def test_free_ball_uses_shell_inertia_and_one_smooth_collision_surface():
    model = basketball_spec().compile()
    assert model.nv == 6 and model.nu == 0
    assert model.geom("surface").size[0] * 2 * math.pi == pytest.approx(0.760)
    assert model.body("basketball").mass[0] == pytest.approx(0.600)
    np.testing.assert_allclose(model.body("basketball").inertia, 2 * MASS * RADIUS**2 / 3)
    assert not model.geom("channels").contype[0] and not model.geom("channels").conaffinity[0]
    assert "ball" not in load_env_cfg("WujiHand2-Baseline").scene.entities
    assert load_env_cfg("WujiHand2-Flat").scene.sensors[0].secondary.pattern == "table"


def test_balance_ramps_only_sampled_commands_and_preserves_held_commands():
    torch.manual_seed(42)
    cfg = balance_env_cfg().commands["twist"]
    env = SimpleNamespace(num_envs=512, device="cpu", common_step_counter=0)
    term = cfg.build(env)
    ids = torch.arange(env.num_envs)
    term.set_command(-0.04, 0.02, 0.1, env_ids=0)
    for step, xy, yaw in [(0, 0.0, 0.0), (2250, 0.05, 0.0), (4000, 0.10, 0.25)]:
        env.common_step_counter = step * 24
        term.reset(ids)
        torch.testing.assert_close(term.command[0], torch.tensor([-0.04, 0.02, 0.1]))
        commands = term.command[1:]
        assert commands[:, :2].norm(dim=-1).max().item() == pytest.approx(xy, abs=1e-5)
        assert yaw * 0.9 <= commands[:, 2].abs().max() <= yaw


@pytest.mark.parametrize("hand", ["right", "left"])
def test_reset_contacts_balance_and_partial_reset(hand):
    cfg = play_env_cfg(balance_env_cfg(num_envs=2, play=True), hand)
    cfg.auto_reset = False
    cfg.commands["twist"].debug_vis = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (2, 1104)
        assert obs["critic"].shape == (2, 279)
        assert mdp.lateral_offset(env).max() < 0.0001
        robot = env.scene["robot"].data
        ball = env.scene["ball"].data
        torch.testing.assert_close(robot.joint_pos[0], torch.tensor(JOINTS))
        torch.testing.assert_close(robot.default_joint_pos[0], torch.tensor(JOINTS) + torch.tensor(PRELOAD))
        for _ in range(12):
            _, reward, terminated, truncated, _ = env.step(torch.zeros(2, 20))
            assert not (terminated | truncated).any()
            assert torch.isfinite(reward).all()
        assert mdp.loaded_tips(env).min() >= 4
        assert mdp.lateral_offset(env).max() < 0.003
        assert not env.scene["palm_contact"].data.found.any()
        assert not env.scene["hand_ground"].data.found.any()
        assert not env.scene["non_tip_contact"].data.found.any()
        assert not mdp.lost_support(env).any()
        assert mdp.track_velocity(env).min() > 0.85
        metrics = BalanceMetrics(env)
        metrics.update(env, torch.tensor([True, False]), torch.zeros(2, 3))
        assert metrics.tracking_passed(slice(None), (0, 0, 0)).tolist() == [True, False]
        assert metrics.summary(slice(None))["loaded_tips_by_env"][1] is None
        state = ball.default_root_state.clone()
        state[0, 0] += 0.2
        state[0, 7] = 0.1
        state[0, 11] = 0.1 / RADIUS
        state[1, 7] = 0.1
        env.scene["ball"].write_root_state_to_sim(state)
        env.sim.forward()
        torch.testing.assert_close(mdp.floor_slip(env), torch.tensor([0.0, 0.1]), atol=1e-6, rtol=0)
        assert mdp.lost_support(env).tolist() == [True, False]
        _, _, terminated, _, _ = env.step(torch.zeros(2, 20))
        assert terminated.tolist() == [True, False]
        assert mdp.track_velocity(env)[0] == 0
        other_velocity = ball.root_link_lin_vel_w[1].clone()
        env.reset(env_ids=torch.tensor([0]))
        torch.testing.assert_close(ball.root_link_pos_w[0], torch.tensor([0.0, 0.0, RADIUS]))
        torch.testing.assert_close(ball.root_link_lin_vel_w[0], torch.zeros(3))
        torch.testing.assert_close(ball.root_link_lin_vel_w[1], other_velocity)
        action = env.action_manager.get_term("joint_pos")
        action.process_actions(torch.full((2, 20), 0.2))
        action.process_actions(torch.full((2, 20), 0.2))
        torch.testing.assert_close(action.target, robot.default_joint_pos + 0.05)
        action.process_actions(torch.zeros(2, 20))
        torch.testing.assert_close(action.target, robot.default_joint_pos)
        assert policy_interface(cfg)["action_mapping"] == "bounded_absolute_stance_offset_v1"
    finally:
        env.close()


def test_actor_uses_hand_history_and_only_critic_sees_ball_motion():
    runner = load_rl_cfg("WujiHand2-Balance")
    assert runner.obs_groups == {"actor": ("actor",), "critic": ("critic", "actor")}
    cfg = balance_env_cfg(num_envs=2, play=True)
    assert "ball_state" not in policy_interface(cfg)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        ball = env.scene["ball"]
        state = ball.data.default_root_state.clone()
        state[0, 0] += 0.02
        state[0, 7] = 0.04
        state[0, 11] = 0.04 / RADIUS
        ball.write_root_state_to_sim(state)
        env.sim.forward()
        # No integration, so the two hands have identical encoder and IMU data.
        obs = env.observation_manager.compute(update_history=True)
        torch.testing.assert_close(obs["actor"][0], obs["actor"][1], atol=0, rtol=0)
        assert not torch.equal(obs["critic"][0], obs["critic"][1])
        torch.testing.assert_close(obs["critic"][:, 96:108], mdp.ball_state(env))

        robot = env.scene["robot"]
        speed = torch.linspace(-0.2, 0.2, 20).repeat(2, 1)
        robot.write_joint_state_to_sim(robot.data.joint_pos.clone(), speed)
        env.sim.forward()
        obs = env.observation_manager.compute(update_history=True)
        torch.testing.assert_close(obs["actor"][:, -20:], speed)
        torch.testing.assert_close(obs["actor"][:, -40:-20], torch.zeros_like(speed))
    finally:
        env.close()


def test_balance_reflects_imu_and_commands_but_preserves_joint_velocity_history():
    obs = torch.arange(1, 1105, dtype=torch.float32)[None]
    reflected = HandAdapter("left", history_length=16, profile="balance").observations_to_policy(obs)
    walking = HandAdapter("left", history_length=16).observations_to_policy(obs[:, : 49 * 16])
    torch.testing.assert_close(reflected[:, : 49 * 16], walking)
    torch.testing.assert_close(reflected[:, 49 * 16 :], obs[:, 49 * 16 :])


def test_full_dr_scales_mass_and_inertia_together_and_resets_to_nominal():
    cfg = balance_env_cfg(num_envs=8)
    cfg.randomization.mode = "fixed"
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        ball = env.scene["ball"]
        body = ball.indexing.root_body_id
        geom = ball.indexing.geom_ids[ball.find_geoms("surface")[0][0]]
        model = env.sim.model
        mass = model.body_mass[:, body]
        friction = model.geom_friction[:, geom, 0]
        torch.testing.assert_close(obs["critic"][:, -2:], torch.stack((mass, friction), dim=-1))
        assert 0.580 <= mass.min() < mass.max() <= 0.620
        assert 0.5 <= friction.min() < friction.max() <= 1.1
        torch.testing.assert_close(model.body_inertia[:, body], (2 / 3 * mass[:, None] * RADIUS**2).expand(-1, 3))
        env.cfg.randomization.mode = "off"
        env.reset(env_ids=torch.tensor([0]))
        assert mass[0] == pytest.approx(MASS)
        assert friction[0] == pytest.approx(0.8)
        assert mass[1:].std() > 0
    finally:
        env.close()
