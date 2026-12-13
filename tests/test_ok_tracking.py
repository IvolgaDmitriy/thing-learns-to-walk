"""One-shot motion contract, contact transition and terminal phase behavior."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from scipy.spatial.transform import Rotation

from thing_learns_to_walk.hand_adapter import HandAdapter
from thing_learns_to_walk.playback import HandPlaybackRunner, play_env_cfg
from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.tasks.dance.motion import validate_reference_kinematics
from thing_learns_to_walk.tasks.dance.runner import DanceOnPolicyRunner
from thing_learns_to_walk.tasks.ok.env_cfg import ok_env_cfg
from thing_learns_to_walk.tasks.ok.evaluation import evaluate_ok, tracking_quality
from thing_learns_to_walk.tasks.ok.mdp import unintended_finger_contact_cost
from thing_learns_to_walk.tasks.ok.motion import DEFAULT_MOTION_FILE, read_reference
from thing_learns_to_walk.tasks.ok.rl_cfg import ok_ppo_cfg


@pytest.mark.parametrize(
    "field,value",
    [
        ("loop", True),
        ("reference_format", "wuji_flange_prototype_v1"),
        ("joint_vel", None),
        ("geometric_contact_mask", None),
    ],
)
def test_loader_rejects_incompatible_motion(tmp_path, field, value):
    with np.load(DEFAULT_MOTION_FILE) as a:
        arrays = {key: a[key] for key in a.files}
    if field == "joint_vel":
        value = arrays[field] + 1
    elif field == "geometric_contact_mask":
        value = np.full_like(arrays[field], 2, dtype=int)
    arrays[field] = np.asarray(value)
    path = tmp_path / "bad.npz"
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError):
        read_reference(path, arrays["joint_names"], arrays["body_names"], arrays["joint_limits"], 0.02)


def test_ok_interface_is_distinct_and_reset_distribution_can_change():
    cfg = ok_env_cfg(1)
    expected = policy_interface(cfg)
    cfg.commands["motion"].reset_mode = "hold"
    validate_interface(expected, policy_interface(cfg))
    assert expected["tracking_reference"]["phase_wrap"].startswith("clamp")
    assert HandAdapter("left", 4, "ok").observation_size == 584


def test_evaluation_excludes_success_in_later_episodes(monkeypatch):
    from thing_learns_to_walk.tasks.ok import evaluation

    command = SimpleNamespace(
        cfg=SimpleNamespace(sampling_mode="start"),
        phase=torch.zeros(2),
        robot_joint_pos=torch.zeros(2, 20),
        joint_pos=torch.zeros(2, 20),
    )
    env = SimpleNamespace(
        num_envs=2, device="cpu", step_dt=0.1, sim=SimpleNamespace(data=SimpleNamespace(qpos=torch.zeros(2, 27)))
    )
    monkeypatch.setattr(evaluation.tracking, "motion", lambda env: command)
    monkeypatch.setattr(evaluation.mdp, "standing", lambda env: torch.ones(2, dtype=torch.bool))
    monkeypatch.setattr(evaluation.mdp, "contact_loads", lambda env: torch.ones(2, 7))
    monkeypatch.setattr(
        evaluation.mdp, "motion_errors", lambda env: (torch.zeros(2, 5), torch.zeros(2, 5), torch.zeros(2))
    )
    calls = []

    def step(actions):
        calls.append(True)
        return {}, torch.zeros(2), torch.tensor([len(calls) == 1, False]), {}

    wrapper = SimpleNamespace(reset=lambda: ({}, {}), step=step)
    result, trace = evaluate_ok(env, wrapper, lambda obs: torch.zeros(2, 20), 0.7)
    assert result["success_fraction"] == 0.5
    assert result["first_held_gesture_s"] == [None, 0.5]
    assert not trace["active"][1:, 0].any()


def test_terminal_reward_cannot_be_collected_before_the_gesture_phase(monkeypatch):
    from thing_learns_to_walk.tasks.ok import mdp

    command = SimpleNamespace(phase=torch.tensor([0.2, 0.6, 0.7, 1.0]))
    monkeypatch.setattr(mdp.tracking, "motion", lambda env: command)
    monkeypatch.setattr(mdp, "standing", lambda env: torch.ones(4, dtype=torch.bool))
    torch.testing.assert_close(mdp.terminal_gesture(None), torch.tensor([0.0, 0.0, 1.0, 1.0]))


def test_tracking_costs_distinguish_large_errors_after_bonuses_vanish(monkeypatch):
    from thing_learns_to_walk.tasks.ok import mdp

    command = SimpleNamespace(
        phase=torch.tensor([0.2, 0.2, 0.2, 0.8, 0.8, 0.8]),
        robot_joint_pos=torch.tensor([0.0, 1.4, 2.1, 0.0, 1.4, 2.1])[:, None].expand(-1, 20),
        joint_pos=torch.zeros(6, 20),
    )
    tips = torch.zeros(6, 5, 3)
    tips[:, :, 0] = torch.tensor([0.0, 0.08, 0.12, 0.0, 0.08, 0.12])[:, None]
    monkeypatch.setattr(mdp.tracking, "motion", lambda env: command)
    monkeypatch.setattr(mdp.tracking, "local_tip_error", lambda env: tips.flatten(1))
    env = SimpleNamespace(num_envs=6)
    assert (mdp.posture_reward(env)[[1, 2, 4, 5]] < 1e-6).all()
    assert (mdp.fingertip_reward(env)[[1, 2, 4, 5]] < 1e-6).all()
    for cost in (mdp.joint_tracking_cost(env), mdp.fingertip_tracking_cost(env)):
        assert torch.isfinite(cost).all()
        assert cost[0] == 0 and cost[3] == 0
        assert cost[2] - cost[1] > 0.5
        assert cost[5] - cost[4] > 0.5
        assert cost[1] > 0 and cost[4] > 0


def test_rise_plane_penalizes_side_roll_but_allows_the_reference_pitch_and_heading(monkeypatch):
    from thing_learns_to_walk.dance.kinematics import PALM_DOWN
    from thing_learns_to_walk.tasks.ok import mdp

    reference = Rotation.from_euler("y", -0.7) * Rotation.from_quat(PALM_DOWN, scalar_first=True)
    poses = [reference, Rotation.from_euler("x", 0.8) * reference, Rotation.from_euler("z", 1.2) * reference]
    gravity = torch.tensor(np.stack([pose.inv().apply([0, 0, -1.0]) for pose in poses]), dtype=torch.float32)
    command = SimpleNamespace(
        robot=SimpleNamespace(
            data=SimpleNamespace(
                projected_gravity_b=gravity, gravity_vec_w=torch.tensor([[0.0, 0.0, -1.0]]).expand(3, -1)
            )
        ),
        anchor_quat_w=torch.tensor(reference.as_quat(scalar_first=True), dtype=torch.float32).expand(3, -1),
    )
    monkeypatch.setattr(mdp.tracking, "motion", lambda env: command)
    cost = mdp.rise_plane_cost(None)
    assert cost[0] < 1e-10 and cost[2] < 1e-10
    assert cost[1] > 0.3


def test_tracking_report_ignores_large_errors_after_first_failure():
    active = np.array([[True, True], [False, True], [False, True]])
    fingers = np.zeros((3, 2, 5))
    fingers[1:, 0] = 100
    arrays = {
        "active": active,
        "phase": np.array([[0.1, 0.1], [0.5, 0.5], [1.0, 1.0]]),
        "finger_joint_rmse_rad": fingers,
        "finger_tip_error_m": fingers,
        "side_tilt_rad": np.array([[0.2, 0.3], [1.4, 0.1], [1.4, 0.05]]),
    }
    quality = tracking_quality(arrays)
    assert quality["rise"]["samples"] == 2
    assert quality["gesture"]["samples"] == 1
    assert quality["hold"]["samples"] == 1
    assert quality["hold"]["joint_rmse_rad_by_finger"] == [0] * 5
    assert quality["gesture"]["max_side_tilt_deg"] == pytest.approx(np.rad2deg(0.1))


@pytest.mark.gpu
@pytest.mark.parametrize("hand", ("right", "left"))
def test_terminal_hold_partial_reset_and_checkpoint_roundtrip(tmp_path, hand):
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        pytest.skip("Torch and Warp CUDA required")
    right = ok_env_cfg(4, play=True)
    right.commands["motion"].debug_vis = False
    cfg = play_env_cfg(right, hand)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
        command = env.command_manager.get_term("motion")
        ids = torch.arange(env.num_envs, device=env.device)
        wrapped.reset()
        command.reset_to_frame(ids, command.motion.time_step_total - 2)
        # Explicit resets write the physical reference and reset the drive.
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.sim.sense()
        validate_reference_kinematics(
            {
                name: getattr(command.motion, "_" + name if name.startswith("body_") else name).cpu().numpy()
                for name in ("joint_pos", "body_pos_w", "body_quat_w")
            }
            | {"tip_pos_w": command.tip_reference.cpu().numpy()},
            command.robot,
            env.sim.mj_model,
        )
        for _ in range(5):
            obs, reward, done, _ = wrapped.step(torch.zeros(4, 20, device=env.device))
            assert not done.any()
            assert torch.isfinite(reward).all() and torch.isfinite(obs["actor"]).all()
            assert (command.time_steps == command.motion.time_step_total - 1).all()
        before = env.sim.data.qpos[1:].clone()
        command.reset_to_frame(ids[:1], 0)
        torch.testing.assert_close(env.sim.data.qpos[1:], before)
        assert command.time_steps[0] == 0
        assert (command.time_steps[1:] == command.motion.time_step_total - 1).all()
        assert env.sim.data.qpos.is_cuda and env.sim.wp_data.qpos.device.is_cuda
        if hand == "right":
            runner = DanceOnPolicyRunner(wrapped, asdict(ok_ppo_cfg()), str(tmp_path), "cuda:0")
            assert next(runner.alg.get_policy().parameters()).is_cuda
            runner.save(str(tmp_path / "model.pt"))
            assert (tmp_path / "motion/reference.npz").read_bytes() == Path(DEFAULT_MOTION_FILE).read_bytes()
            playback = HandPlaybackRunner(wrapped, asdict(ok_ppo_cfg()), right, "cuda:0")
            playback.load(str(tmp_path / "model.pt"), load_cfg={"actor": True})
            actions = playback.get_inference_policy()(wrapped.get_observations())
            assert actions.shape == (4, 20) and torch.isfinite(actions).all()
            transfer_cfg = ok_ppo_cfg()
            transfer_cfg.initial_checkpoint = str(tmp_path / "model.pt")
            transfer_cfg.initial_checkpoint_mode = "finetune"
            transfer_cfg.freeze_actor_normalizer = True
            transferred = DanceOnPolicyRunner(wrapped, asdict(transfer_cfg), device="cuda:0")
            assert transferred.initialization_mode == "finetune"
            assert transferred.current_learning_iteration == 0
            assert not transferred.alg.optimizer.state
            assert transferred.alg.critic.obs_normalizer.count == 0
            assert transferred.alg.get_policy().obs_normalizer.until == 0
            for name, value in runner.alg.get_policy().state_dict().items():
                torch.testing.assert_close(value, transferred.alg.get_policy().state_dict()[name], atol=0, rtol=0)
            for name, value in transferred.alg.critic.state_dict().items():
                if "weight" in name:
                    assert not torch.equal(value, runner.alg.critic.state_dict()[name])
    finally:
        env.close()


def test_ok_ring_is_allowed_only_after_rise_and_other_pairs_remain_penalized():
    # Three worlds: thumb/index during rise, thumb/index during the gesture,
    # and thumb/index plus a ring/little contact during the gesture.
    scene = {}
    for second in range(2, 6):
        distances = torch.ones(3, second - 1, 4)
        if second == 2:
            distances[:] = -0.001
        if second == 5:
            distances[2, -1] = -0.001
        scene[f"finger_pairs_{second}"] = SimpleNamespace(data=SimpleNamespace(dist_history=distances))
    command = SimpleNamespace(phase=torch.tensor([0.3, 0.5, 0.5]))
    env = SimpleNamespace(scene=scene, command_manager=SimpleNamespace(get_term=lambda name: command))
    torch.testing.assert_close(unintended_finger_contact_cost(env), torch.tensor([1.0, 0.0, 1.0]))
