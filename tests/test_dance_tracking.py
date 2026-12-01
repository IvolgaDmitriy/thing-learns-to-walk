"""Physical tracking interfaces and reference resets, without policy learning."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from thing_learns_to_walk.hand_adapter import HandAdapter
from thing_learns_to_walk.playback import HandPlaybackRunner, play_env_cfg
from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.tasks.dance import mdp
from thing_learns_to_walk.tasks.dance.evaluation import evaluate_tracking
from thing_learns_to_walk.tasks.dance.motion import read_reference, validate_reference_kinematics
from thing_learns_to_walk.tasks.dance.runner import DanceOnPolicyRunner


def tracking_cfg(path, *, play=True):
    cfg = load_env_cfg("WujiHand2-Dance", play=play)
    cfg.scene.num_envs = 3
    cfg.commands["motion"].motion_file = str(path)
    cfg.commands["motion"].debug_vis = False
    return cfg


@pytest.fixture(scope="module")
def dance_pair(dance_motion_file):
    right_cfg = tracking_cfg(dance_motion_file)
    right = ManagerBasedRlEnv(right_cfg, device="cpu")
    try:
        left = ManagerBasedRlEnv(play_env_cfg(right_cfg, "left"), device="cpu")
        try:
            yield right, left
        finally:
            left.close()
    finally:
        right.close()


@pytest.fixture(params=(0, 1), ids=("right", "left"))
def dance_env(dance_pair, request):
    env = dance_pair[request.param]
    command = env.command_manager.get_term("motion")
    command.cfg.sampling_mode = "start"
    command.bin_failed_count.zero_()
    command._current_bin_failed.zero_()
    env.reset(seed=42)
    return env


def set_frame(env, frame, ids=None):
    ids = torch.arange(env.num_envs) if ids is None else ids
    command = env.command_manager.get_term("motion")
    command.reset_to_frame(ids, frame)
    env.scene.write_data_to_sim()
    env.sim.forward()
    command.update_relative_body_poses()
    env.sim.sense()


def test_reference_states_match_native_fk_and_controller_reset(dance_env):
    env = dance_env
    command = env.command_manager.get_term("motion")
    set_frame(env, 347)
    torch.testing.assert_close(command.robot_anchor_pos_w, command.anchor_pos_w, atol=1e-6, rtol=0)
    torch.testing.assert_close(command.robot_body_pos_w, command.body_pos_w, atol=1e-5, rtol=0)
    torch.testing.assert_close(command.robot_tip_pos_w, command.tip_pos_w, atol=1e-5, rtol=0)
    torch.testing.assert_close(command.robot_body_lin_vel_w, command.body_lin_vel_w, atol=2e-3, rtol=0)
    torch.testing.assert_close(command.robot_body_ang_vel_w, command.body_ang_vel_w, atol=0.02, rtol=0)
    action = env.action_manager.get_term("joint_pos")
    motor = env.scene["robot"].actuators[0]
    torch.testing.assert_close(action.target, command.joint_pos)
    torch.testing.assert_close(motor.filtered, command.joint_pos[:, motor.target_ids])
    torch.testing.assert_close(motor._delay_buffer.compute()[..., 0], motor.filtered)
    torch.testing.assert_close(mdp.drive_state(env) + command.robot.data.default_joint_pos, motor.filtered)
    assert motor.initialized.all()
    assert (motor.cfg.delay_min_lag, motor.cfg.delay_max_lag, motor.cfg.cutoff_hz) == (4, 4, 3)


def test_dance_has_absolute_uniform_pd_gains_on_both_physical_hands(dance_env):
    model = dance_env.sim.mj_model
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], 1.0, rtol=0, atol=0)
    np.testing.assert_allclose(model.actuator_biasprm[:, 1], -1.0, rtol=0, atol=0)
    np.testing.assert_allclose(model.actuator_biasprm[:, 2], -0.03, rtol=0, atol=0)
    assert model.actuator_forcelimited.all()


def test_actor_history_is_independent_of_global_translation_and_yaw(dance_env):
    env = dance_env
    command = env.command_manager.get_term("motion")
    set_frame(env, 347)
    env.sim.data.qvel.zero_()
    env.sim.forward()
    ids = torch.arange(env.num_envs)
    env.observation_manager.reset(ids)
    before = {key: value.clone() for key, value in env.observation_manager.compute(update_history=True).items()}
    before_local_reward = mdp.track_local_tips(env)
    before_world_reward = mdp.track_tips(env)
    yaw = quat_from_euler_xyz(torch.zeros(env.num_envs), torch.zeros(env.num_envs), torch.full((env.num_envs,), 0.7))
    env.sim.data.qpos[:, :3] += torch.tensor([0.03, -0.02, 0.01])
    env.sim.data.qpos[:, 3:7] = quat_mul(yaw, env.sim.data.qpos[:, 3:7])
    env.sim.forward()
    command.update_relative_body_poses()
    env.observation_manager.reset(ids)
    after = env.observation_manager.compute(update_history=True)
    # Encoders, gravity and palm-frame gyro are unchanged. Global pose is
    # privileged training state, so only the critic may detect this change.
    torch.testing.assert_close(after["actor"], before["actor"], atol=1e-5, rtol=0)
    assert not torch.allclose(after["critic"], before["critic"])
    torch.testing.assert_close(mdp.track_local_tips(env), before_local_reward, atol=1e-6, rtol=0)
    assert (before_world_reward - mdp.track_tips(env) > 0.5).all()


def test_local_tip_error_is_reproducible_with_fixed_base_encoder_fk(dance_env):
    env = dance_env
    command = env.command_manager.get_term("motion")
    set_frame(env, 347)
    torch.testing.assert_close(mdp.reference_gravity(env), command.robot.data.projected_gravity_b, atol=1e-6, rtol=0)
    env.sim.data.qpos[:, 13] += 0.08
    env.sim.forward()
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    palm = model.body("robot/right_palm_link").id
    tips = [model.site(f"robot/right_finger{finger}_tip").id for finger in range(1, 6)]

    def encoder_fk(joints):
        # Arbitrary fixed root: this computation needs no measured root pose.
        data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        data.qpos[7:] = joints.numpy()
        mujoco.mj_kinematics(model, data)
        rotation = data.xmat[palm].reshape(3, 3)
        return (data.site_xpos[tips] - data.xpos[palm]) @ rotation

    expected = np.stack(
        [
            encoder_fk(target) - encoder_fk(actual)
            for target, actual in zip(command.joint_pos, command.robot_joint_pos, strict=True)
        ]
    ).reshape(env.num_envs, 15)
    assert np.linalg.norm(expected) > 0.001
    np.testing.assert_allclose(mdp.local_tip_error(env).numpy(), expected, atol=1e-6, rtol=0)


def test_partial_reset_preserves_other_worlds_and_their_drive_buffers(dance_env, monkeypatch):
    env = dance_env
    command = env.command_manager.get_term("motion")
    set_frame(env, 347)
    before_pose = env.sim.data.qpos.clone()
    before_frame = command.time_steps.clone()
    motor = env.scene["robot"].actuators[0]
    before_filter = motor.filtered.clone()
    before_delay = motor._delay_buffer.compute().clone()
    monkeypatch.setattr(command.cfg, "sampling_mode", "uniform")
    obs, _ = env.reset(env_ids=torch.tensor([1]))
    other = torch.tensor([0, 2])
    torch.testing.assert_close(env.sim.data.qpos[other], before_pose[other], atol=0, rtol=0)
    torch.testing.assert_close(command.time_steps[other], before_frame[other], atol=0, rtol=0)
    torch.testing.assert_close(motor.filtered[other], before_filter[other], atol=0, rtol=0)
    torch.testing.assert_close(motor._delay_buffer.compute()[other], before_delay[other], atol=0, rtol=0)
    torch.testing.assert_close(env.action_manager.get_term("joint_pos").target[1], command.joint_pos[1])
    assert obs["actor"].shape == (3, 584) and obs["critic"].shape == (3, 367)
    torch.testing.assert_close(command.robot_tip_pos_w[1], command.tip_pos_w[1], atol=1e-5, rtol=0)


def test_phase_wrap_and_mixed_reset_dt_never_teleport_the_robot(dance_env):
    env = dance_env
    command = env.command_manager.get_term("motion")
    total = command.motion.time_step_total
    assert total == 1200
    command.time_steps[:] = torch.tensor([42, 43, total - 1])
    qpos, qvel = env.sim.data.qpos.clone(), env.sim.data.qvel.clone()
    command.compute(torch.tensor([env.step_dt, 0, env.step_dt]))
    assert command.time_steps.tolist() == [43, 43, 0]
    torch.testing.assert_close(env.sim.data.qpos[:], qpos, atol=0, rtol=0)
    torch.testing.assert_close(env.sim.data.qvel[:], qvel, atol=0, rtol=0)
    command.compute(0, env_ids=torch.tensor([0]))
    assert command.time_steps.tolist() == [43, 43, 0]


def test_finite_physics_rollout_with_all_tracking_terms(dance_env):
    env = dance_env
    for _ in range(35):
        obs, rewards, _, _, _ = env.step(torch.zeros(env.num_envs, 20))
        assert torch.isfinite(rewards).all()
        assert all(torch.isfinite(values).all() for values in obs.values())
        assert torch.isfinite(mdp.com_margin(env)).all()
    assert len(env.reward_manager.active_terms) == 24


def test_physics_reward_and_post_step_observation_use_the_same_reference_frame(dance_env, monkeypatch):
    env = dance_env
    command = env.command_manager.get_term("motion")
    set_frame(env, 347)
    phases = []
    original = env.reward_manager.compute

    def capture_phase(*args, **kwargs):
        phases.append(command.time_steps.clone())
        return original(*args, **kwargs)

    monkeypatch.setattr(env.reward_manager, "compute", capture_phase)
    env.step(torch.zeros(env.num_envs, 20))
    torch.testing.assert_close(phases[0], torch.full_like(command.time_steps, 348))
    torch.testing.assert_close(command.time_steps, phases[0])
    original_termination = env.termination_manager.compute

    def reset_one_world():
        result = original_termination().clone()
        result[1] = True
        return result

    monkeypatch.setattr(env.termination_manager, "compute", reset_one_world)
    env.step(torch.zeros(env.num_envs, 20))
    torch.testing.assert_close(phases[1], torch.full_like(command.time_steps, 349))
    torch.testing.assert_close(command.time_steps, torch.tensor([349, 0, 349]))


def test_gesture_objective_does_not_average_the_fingers_with_tripod_errors(monkeypatch):
    actual = torch.zeros(2, 20)
    target = torch.zeros_like(actual)
    actual.reshape(2, 5, 4)[:, (0, 2, 4)] = 0.4
    command = SimpleNamespace(robot_joint_pos=actual, joint_pos=target)
    monkeypatch.setattr(mdp, "motion", lambda env: command)
    env = SimpleNamespace(num_envs=2)
    torch.testing.assert_close(mdp.track_joints(env, gestures_only=True), torch.ones(2))
    assert (mdp.track_joints(env) < 0.5).all()
    actual.reshape(2, 5, 4)[:, (1, 3)] = 0.4
    assert (mdp.track_joints(env, std=0.12, gestures_only=True) < 0.01).all()


def test_tracking_evaluation_never_counts_later_episodes_as_survival(dance_env, monkeypatch):
    wrapper = RslRlVecEnvWrapper(dance_env, clip_actions=1.0)
    original = wrapper.step
    steps = 0

    def injected_failure(actions):
        nonlocal steps
        obs, rewards, dones, extras = original(actions)
        steps += 1
        dones = dones.clone()
        if steps in (5, 25):
            dones[0] = True
        return obs, rewards, dones, extras

    monkeypatch.setattr(wrapper, "step", injected_failure)
    result, trace = evaluate_tracking(dance_env, wrapper, lambda obs: torch.zeros(dance_env.num_envs, 20), seconds=0.6)
    assert result["start_frames"] == [0, 400, 800]
    assert result["episode_duration_s"][0] == pytest.approx(0.1)
    assert not result["survived_by_env"][0]
    assert result["resets_by_env"][0] >= 2
    assert trace["active"][:5, 0].all()
    assert not trace["active"][5:, 0].any()
    dance_env.reset(seed=42)


def test_full_left_actor_history_matches_the_canonical_right_state(dance_pair):
    canonical = []
    for hand, env in zip(("right", "left"), dance_pair, strict=True):
        env.reset(seed=42)
        set_frame(env, 389)
        env.observation_manager.reset(torch.arange(env.num_envs))
        obs = env.observation_manager.compute(update_history=True)
        canonical.append(HandAdapter(hand, 4, "dance").observations_to_policy(obs["actor"]))
    torch.testing.assert_close(canonical[0], canonical[1], atol=1e-4, rtol=0)


def test_sampling_state_can_be_restored_and_rejects_incompatible_bins(dance_env):
    command = dance_env.command_manager.get_term("motion")
    command.bin_failed_count[:] = torch.linspace(0, 2, command.bin_count)
    saved = command.sampling_state_dict()
    command.bin_failed_count.zero_()
    command.load_sampling_state_dict(saved)
    torch.testing.assert_close(command.bin_failed_count.cpu(), saved["bin_failed_count"])
    with pytest.raises(ValueError, match="incompatible"):
        command.load_sampling_state_dict({"version": 1, "bin_failed_count": torch.ones(2)})


def test_reference_validation_and_policy_hash_are_bound_to_the_clip(dance_motion_file, dance_pair, tmp_path):
    robot = dance_pair[0].scene["robot"]
    limits = robot.data.joint_pos_limits[0].numpy()
    with np.load(dance_motion_file) as source:
        arrays = {name: source[name] for name in source.files}
    for name, value, message in (
        ("fps", np.array(100), "FPS"),
        ("hand_side", np.array("left"), "right-hand"),
        ("joint_names", arrays["joint_names"][::-1], "joint names"),
        ("body_names", arrays["body_names"][::-1], "body names"),
        ("joint_vel", arrays["joint_vel"] * 57.2958, "velocities"),
    ):
        path = tmp_path / f"bad_{name}.npz"
        np.savez_compressed(path, **{**arrays, name: value})
        with pytest.raises(ValueError, match=message):
            read_reference(path, robot.joint_names, robot.body_names, limits, 0.02)
    changed = tmp_path / "changed.npz"
    np.savez_compressed(changed, **arrays, note=np.array("another archive"))
    first, second = tracking_cfg(dance_motion_file), tracking_cfg(changed)
    with pytest.raises(ValueError, match="tracking_reference"):
        validate_interface(policy_interface(first), policy_interface(second))


def test_reference_geometry_and_quaternion_conventions_are_checked(dance_pair, dance_motion_file):
    env = dance_pair[0]
    robot = env.scene["robot"]
    arrays = read_reference(
        dance_motion_file, robot.joint_names, robot.body_names, robot.data.joint_pos_limits[0].numpy(), env.step_dt
    )
    validate_reference_kinematics(arrays, robot, env.sim.mj_model)
    arrays["tip_pos_w"] = arrays["tip_pos_w"] * 1000
    with pytest.raises(ValueError, match="kinematics"):
        validate_reference_kinematics(arrays, robot, env.sim.mj_model)


def test_public_training_configuration_parses_without_starting_learning(dance_motion_file, tmp_path):
    import mjlab
    import tyro
    from mjlab.scripts.train import TrainConfig

    cfg = tyro.cli(
        TrainConfig,
        default=TrainConfig.from_task("WujiHand2-Dance"),
        args=[
            "--env.commands.motion.motion-file",
            str(dance_motion_file),
            "--env.scene.num-envs",
            "3",
            "--agent.seed",
            "43",
            "--agent.logger",
            "tensorboard",
            "--agent.initial-checkpoint",
            str(tmp_path / "model.pt"),
            "--agent.freeze-actor-normalizer",
            "True",
            "--log-root",
            str(tmp_path),
        ],
        config=mjlab.TYRO_FLAGS,
    )
    assert cfg.env.commands["motion"].motion_file == str(dance_motion_file)
    assert cfg.env.scene.num_envs == 3 and cfg.agent.seed == 43
    assert cfg.log_root == str(tmp_path) and cfg.agent.logger == "tensorboard"
    assert cfg.agent.initial_checkpoint == str(tmp_path / "model.pt")
    assert cfg.agent.freeze_actor_normalizer


def test_viser_listener_denial_fails_before_background_startup(monkeypatch):
    import socket

    from thing_learns_to_walk.viewer.viewer import check_viser_listener

    def denied(*args):
        raise PermissionError("listening sockets denied")

    monkeypatch.setattr(socket, "socket", denied)
    with pytest.raises(RuntimeError, match="--viewer none"):
        check_viser_listener("127.0.0.1")


def test_actual_com_polygon_uses_winding_and_loaded_contacts(monkeypatch):
    positions = torch.zeros(4, 5, 3)
    positions[:, (0, 2, 4), :2] = torch.tensor([[0, 0], [1, 0], [0, 1]], dtype=torch.float32)
    positions[1, (0, 2, 4)] = positions[1, (4, 2, 0)]
    loaded = torch.ones(4, 5, dtype=torch.bool)
    loaded[3, 2] = False
    com = torch.tensor([[0.2, 0.2, 0.1], [0.2, 0.2, 0.1], [-0.1, 0.2, 0.1], [0.2, 0.2, 0.1]])
    monkeypatch.setattr(mdp, "contact_state", lambda env: (loaded, torch.ones(4, 5), positions))
    monkeypatch.setattr(mdp, "center_of_mass", lambda env: com)
    torch.testing.assert_close(mdp.com_margin(None), torch.tensor([0.2, 0.2, -0.1, -0.02]))


def test_slip_measures_contact_point_velocity_not_link_origin(monkeypatch):
    positions = torch.tensor([[[1.0, 0, 0]] * 5])
    linear = torch.tensor([[[0.0, -1, 0]] * 5])
    robot = SimpleNamespace(
        body_link_pos_w=torch.zeros(1, 5, 3),
        body_link_lin_vel_w=linear,
        body_link_ang_vel_w=torch.tensor([[[0.0, 0, 1]] * 5]),
    )
    command = SimpleNamespace(robot=SimpleNamespace(data=robot), distal_ids=list(range(5)))
    monkeypatch.setattr(mdp, "motion", lambda env: command)
    monkeypatch.setattr(mdp, "contact_state", lambda env: (torch.ones(1, 5, dtype=torch.bool), None, positions))
    torch.testing.assert_close(mdp.support_slip(None), torch.zeros(1))
    linear[:, :, 0] = 0.02
    torch.testing.assert_close(mdp.support_slip(None), torch.ones(1))


def test_checkpoint_archives_motion_and_sampling_without_learning(dance_motion_file, tmp_path):
    cfg = tracking_cfg(dance_motion_file)
    agent = load_rl_cfg("WujiHand2-Dance")
    agent.actor.hidden_dims = agent.critic.hidden_dims = (16, 8)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1)
        runner = DanceOnPolicyRunner(wrapped, asdict(agent), log_dir=str(tmp_path))
        command = env.command_manager.get_term("motion")
        command.bin_failed_count[:] = torch.arange(command.bin_count)
        before = {name: value.clone() for name, value in runner.alg.get_policy().state_dict().items()}
        checkpoint = tmp_path / "model.pt"
        runner.save(str(checkpoint))
        archived = tmp_path / "motion/reference.npz"
        assert archived.read_bytes() == Path(dance_motion_file).read_bytes()
        command.bin_failed_count.zero_()
        runner.load(str(checkpoint))
        torch.testing.assert_close(command.bin_failed_count, torch.arange(command.bin_count).float())
        for name, value in runner.alg.get_policy().state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        assert not runner.alg.optimizer.state
        runtime = HandPlaybackRunner(wrapped, asdict(agent), cfg)
        runtime.load(str(checkpoint), load_cfg={"actor": True})
        actions = runtime.get_inference_policy()(wrapped.get_observations())
        assert actions.shape == (3, 20) and torch.isfinite(actions).all()
    finally:
        env.close()


def test_training_precision_curriculum_restores_the_checkpoint_clock(dance_motion_file, tmp_path):
    cfg = tracking_cfg(dance_motion_file, play=False)
    play = tracking_cfg(dance_motion_file)
    validate_interface(policy_interface(cfg), policy_interface(play))
    assert not play.curriculum
    agent = load_rl_cfg("WujiHand2-Dance")
    agent.actor.hidden_dims = agent.critic.hidden_dims = (16, 8)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1)
        runner = DanceOnPolicyRunner(wrapped, asdict(agent), log_dir=str(tmp_path))
        names = ("gesture_position", "fingertips", "local_fingertips")

        def tolerances():
            return tuple(env.reward_manager.get_term_cfg(name).params["std"] for name in names)

        assert tolerances() == (0.20, 0.012, 0.012)
        env.common_step_counter = 12_000
        env.reset()
        assert tolerances() == (0.09, 0.006, 0.006)
        checkpoint = tmp_path / "model.pt"
        runner.save(str(checkpoint))
        env.common_step_counter = 0
        env.reset()
        assert tolerances() == (0.20, 0.012, 0.012)
        runner.load(str(checkpoint))
        assert env.common_step_counter == 12_000
        assert tolerances() == (0.09, 0.006, 0.006)
        env.common_step_counter = 24_000
        env.reset()
        assert tolerances() == (0.06, 0.004, 0.004)
        assert tolerances() == tuple(play.rewards[name].params["std"] for name in names)
    finally:
        env.close()
