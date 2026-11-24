"""Physical placement, isolated resets and the held recovery criterion."""

import mujoco
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.tasks.get_up.contact import finger_contact_cost
from thing_learns_to_walk.tasks.get_up.env_cfg import HeldStand, alignment, standing


def test_random_table_resets_cover_both_hemispheres_and_preserve_other_worlds():
    cfg = load_env_cfg("WujiHand2-GetUp", play=True)
    cfg.scene.num_envs = 24
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset(seed=69)
        assert obs["actor"].shape == (24, 392) and obs["critic"].shape == (24, 295)
        up = alignment(env)
        assert up.min() < -0.8 and up.max() > 0.8
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        table = model.geom("table").id
        qpos = env.sim.data.qpos.clone()
        for pose in qpos.numpy():
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            distances = data.contact.dist[(data.contact.geom == table).any(axis=1)]
            assert np.all(data.contact.dist >= -2e-5)
            # Geometrically tangent meshes can be just outside the contact margin.
            if len(distances) == 0:
                data.qpos[2] -= 0.0001
                mujoco.mj_forward(model, data)
            assert (data.contact.geom == table).any()
        target = env.action_manager.get_term("joint_pos").target
        torch.testing.assert_close(target, env.scene["robot"].data.joint_pos)
        env.reset(env_ids=torch.tensor([3]))
        torch.testing.assert_close(qpos[:3], env.sim.data.qpos[:3])
        torch.testing.assert_close(qpos[4:], env.sim.data.qpos[4:])
        assert not torch.equal(qpos[3], env.sim.data.qpos[3])
        env.reset(seed=69)
        torch.testing.assert_close(qpos, env.sim.data.qpos[:])
    finally:
        env.close()


def test_held_stand_requires_consecutive_ticks_and_stationary_loaded_stance():
    cfg = load_env_cfg("WujiHand2-GetUp", play=True)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset(seed=69)
        metric = HeldStand(None, env)
        assert not metric(env).any()
        robot = env.scene["robot"]
        ids = torch.arange(2)
        reference = cfg.events["reset"].params["reference"]
        state = robot.data.default_root_state.clone()
        state[:, :7] = torch.tensor(reference["root"])
        robot.write_root_state_to_sim(state, env_ids=ids)
        joints = torch.tensor(reference["joint_pos"]).expand(2, -1)
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        robot.actuators[0].reset(ids)
        env.action_manager.reset(ids)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.sim.sense()
        for _ in range(40):
            env.step(torch.zeros(2, 20))
        assert standing(env).all()
        assert not finger_contact_cost(env).any()
        for _ in range(24):
            assert not metric(env).any()
        assert metric(env).all()
        env.reset(env_ids=ids[:1])
        metric.reset(ids[:1])
        assert metric(env).tolist() == [0.0, 1.0]
    finally:
        env.close()


@pytest.mark.parametrize("play", [False, True])
def test_zero_twist_history_and_accumulated_targets(play):
    cfg = load_env_cfg("WujiHand2-GetUp", play=play)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset(seed=69)
        robot = env.scene["robot"].data
        action = env.action_manager.get_term("joint_pos")
        expected = robot.joint_pos.clone()
        lower, upper = robot.joint_pos_limits.unbind(-1)
        for i in range(10):
            assert obs["actor"].shape == (2, 392) and obs["critic"].shape == (2, 295)
            assert not obs["actor"][:, -24:].any()
            assert not obs["critic"][:, 46:49].any()
            request = torch.full_like(expected, 0.5 if i < 5 else 0.0)
            expected = (expected + 0.06 * request.tanh()).clamp(lower, upper)
            obs, *_ = env.step(request)
            torch.testing.assert_close(action.target, expected)
    finally:
        env.close()


def test_recovery_critic_receives_pad_state_and_reset_scoped_dr():
    cfg = load_env_cfg("WujiHand2-GetUp")
    flat = load_env_cfg("WujiHand2-Flat")
    agent = load_rl_cfg("WujiHand2-GetUp")
    flat_agent = load_rl_cfg("WujiHand2-Flat")
    assert agent.critic == flat_agent.critic and agent.obs_groups == flat_agent.obs_groups
    assert cfg.imu == flat.imu and cfg.randomization == flat.randomization
    assert cfg.curriculum == flat.curriculum
    assert {k: v for k, v in cfg.events.items() if k != "reset"} == {
        k: v for k, v in flat.events.items() if k != "reset"
    }
    assert (
        cfg.observations["critic"].terms["domain_state"].func
        is not flat.observations["critic"].terms["domain_state"].func
    )
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.common_step_counter = 191_999
        obs, _ = env.reset(seed=42)
        assert not env.randomization_state.levels.any()
        assert not obs["critic"][:, -1].any()
        obs, *_ = env.step(torch.zeros(2, 20))
        pad = env.scene["pad_contact"]
        torch.testing.assert_close(obs["critic"][:, -26:-21], pad.qualified.float())
        torch.testing.assert_close(obs["critic"][:, -11:-6], pad.valid_force.clamp(max=20) / 10)
        torch.testing.assert_close(obs["critic"][:, -1], torch.full((2,), env.step_dt / 10))
        obs, _ = env.reset(env_ids=torch.tensor([1]))
        assert env.randomization_state.levels.tolist() == [0.0, 1.0]
        torch.testing.assert_close(obs["critic"][:, -1], torch.tensor([env.step_dt / 10, 0]))
        # DR level is the last value in the 169-element dynamics block.
        torch.testing.assert_close(obs["critic"][:, 96 + 168], env.randomization_state.levels)
    finally:
        env.close()


def test_inter_finger_contact_counts_ring_and_little_once_across_links_and_substeps():
    cfg = load_env_cfg("WujiHand2-GetUp", play=True)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset(seed=69)
        robot = env.scene["robot"]
        ids = torch.arange(2)
        state = robot.data.default_root_state.clone()
        state[:, 2] = 0.4
        robot.write_root_state_to_sim(state, env_ids=ids)
        joints = robot.data.default_joint_pos.clone()
        # Bring the little finger against the ring finger in world 1 only.
        joints[1, robot.find_joints("right_finger5_joint2")[0]] = 0
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        env.sim.forward()
        env.sim.sense()
        for tick in range(1, cfg.decimation + 1):
            env.scene.update(env.physics_dt)
            torch.testing.assert_close(finger_contact_cost(env), torch.tensor([0.0, tick / cfg.decimation]))
        assert env.scene["finger_pairs_5"].data.dist[1, 3] < 0
        env.reset(env_ids=ids[1:])
        assert not finger_contact_cost(env).any()
    finally:
        env.close()
