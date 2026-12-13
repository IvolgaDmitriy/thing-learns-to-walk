"""Middle-finger command constraints, release gating and native reset behavior."""

import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.tasks.ok import mdp
from thing_learns_to_walk.tasks.ok.control import MiddleFingerGuard, OkPositionAction, OkPositionActionCfg
from thing_learns_to_walk.tasks.ok.env_cfg import ok_env_cfg


def make_guard(num_envs=2):
    cfg = OkPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale=0.06)
    return MiddleFingerGuard(cfg, num_envs, "cpu", 0.02)


def test_repeated_opening_commands_cannot_leave_the_locked_corridor_or_jump_targets():
    guard = make_guard()
    previous = torch.tensor([1.2, 0.0, 1.5, 0.8] * 5).repeat(2, 1)
    limits = torch.tensor([-1.0, 2.0]).repeat(2, 20, 1)
    step = guard.cfg.scale * math.tanh(1)
    for _ in range(80):
        desired = previous.clone()
        desired[:, 8:12] += torch.tensor([-step, step, -step, -step])
        result = guard.project(desired, previous, limits)
        assert (abs(result - previous) <= step + 1e-7).all()
        torch.testing.assert_close(result[:, :8], desired[:, :8])
        torch.testing.assert_close(result[:, 12:], desired[:, 12:])
        assert (result[:, [8, 10, 11]] >= torch.tensor([1.1, 1.4, 0.7]) - 1e-6).all()
        assert (abs(result[:, 9]) <= 0.1 + 1e-6).all()
        previous = result


def test_release_requires_continuous_readiness_then_blends_and_resets_per_world():
    guard = make_guard()
    for _ in range(10):
        guard.update(torch.tensor([True, False]))
    guard.update(torch.tensor([False, True]))
    assert not guard.released.any()
    for _ in range(14):
        guard.update(torch.tensor([True, True]))
    assert guard.released.tolist() == [False, True]
    guard.update(torch.tensor([True, False]))
    assert guard.released.all()
    assert 0 < guard.release_fraction[0] < guard.release_fraction[1] < 1
    # Once permitted, a momentary loss of readiness does not slam the finger shut.
    for _ in range(30):
        guard.update(torch.tensor([False, False]))
    torch.testing.assert_close(guard.release_fraction, torch.ones(2))
    guard.reset(torch.tensor([0]))
    torch.testing.assert_close(guard.state()[0], torch.zeros(3))
    assert guard.released[1] and guard.release_fraction[1] == 1
    previous = torch.zeros(2, 20)
    desired = previous - 0.02
    limits = torch.tensor([-1.0, 2.0]).repeat(2, 20, 1)
    torch.testing.assert_close(guard.project(desired, previous, limits)[1], desired[1])


def test_release_uses_time_encoders_and_imu_without_contacts_or_linear_velocity(monkeypatch):
    cfg = OkPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale=0.06)
    action = OkPositionAction.__new__(OkPositionAction)
    action.cfg = cfg
    action.guard = MiddleFingerGuard(cfg, 6, "cpu", 0.02)
    joints = torch.tensor([1.2, 0, 1.5, 0.8] * 5).repeat(6, 1)
    joints[:, 1] = -1
    joints[1, 10] = 0.5
    joints[2, 1] = 0
    gyro = torch.zeros(6, 3)
    gyro[4, 0] = 1
    frames = torch.full((6,), 200)
    frames[3] = 100
    command = SimpleNamespace(
        robot_joint_pos=joints,
        time_steps=frames,
        robot=SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=gyro)),
    )
    action._env = SimpleNamespace(step_dt=0.02, command_manager=SimpleNamespace(get_term=lambda name: command))

    def forbidden(*args):
        raise AssertionError("A deployable guard must never request tactile inputs")

    monkeypatch.setattr(mdp, "contact_loads", forbidden)
    tilt = torch.zeros(6)
    tilt[5] = math.radians(15)
    monkeypatch.setattr(mdp, "tilt_error", lambda env, final=False: tilt)
    assert action.ready_to_release().tolist() == [True, False, False, False, False, False]


@pytest.mark.gpu
@pytest.mark.parametrize("hand", ("right", "left"))
def test_guarded_native_rollout_partial_resets_and_post_gesture_starts(hand):
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        pytest.skip("Torch and Warp CUDA required")
    right = ok_env_cfg(2, play=True)
    right.commands["motion"].debug_vis = False
    env = ManagerBasedRlEnv(play_env_cfg(right, hand), device="cuda:0")
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1)
        wrapped.reset()
        term = env.action_manager.get_term("joint_pos")
        command = env.command_manager.get_term("motion")
        assert not term.guard.released.any()
        actions = torch.zeros(2, 20, device=env.device)
        actions[:, [8, 10, 11]] = -1
        actions[:, 9] = 1
        for _ in range(20):
            previous = term.target.clone()
            obs, reward, done, _ = wrapped.step(actions)
            assert not done.any()
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
            assert (abs(term.target - previous) <= 0.06 * math.tanh(1) + 1e-6).all()
        assert not term.guard.released.any()
        command.reset_to_frame(torch.tensor([1], device=env.device), command.motion.time_step_total - 1)
        assert term.guard.released.tolist() == [False, True]
        assert term.guard.release_fraction.tolist() == [0, 1]
        for _ in range(3):
            obs, _, _, _ = wrapped.step(torch.zeros_like(actions))
            assert obs["actor"].shape == (2, 584)
            assert obs["critic"].shape == (2, 185)
        assert env.sim.data.qpos.is_cuda and env.sim.wp_data.qpos.device.is_cuda
        term.reset(torch.tensor([0], device=env.device))
        assert term.guard.released.tolist() == [False, True]
    finally:
        env.close()
