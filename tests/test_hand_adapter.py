"""Check anatomical reflection, history layout and frozen checkpoint inference."""

from dataclasses import asdict

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_rl_cfg
from tensordict import TensorDict

from thing_learns_to_walk.hand_adapter import AdaptedHandPolicy, HandAdapter
from thing_learns_to_walk.playback import HandPlaybackRunner, play_env_cfg
from thing_learns_to_walk.policy import file_sha256, policy_interface
from thing_learns_to_walk.runner import HandOnPolicyRunner
from thing_learns_to_walk.tasks import TASKS
from thing_learns_to_walk.tasks.baseline.locomotion import mirror_root


@pytest.mark.parametrize("history", [1, 8])
def test_adapter_converts_every_history_sample_without_mutating_input(history):
    raw = torch.arange(2 * 49 * history, dtype=torch.float64).reshape(2, -1) + 1
    original = raw.clone()
    left = HandAdapter("left", history)
    result = left.observations_to_policy(raw)
    # Explicit term boundaries distinguish term-major history from frame-major.
    gravity = result[:, 20 * history : 23 * history].reshape(2, history, 3)
    angular = result[:, 23 * history : 26 * history].reshape(2, history, 3)
    command = result[:, 46 * history :].reshape(2, history, 3)
    torch.testing.assert_close(
        gravity, raw[:, 20 * history : 23 * history].reshape(2, history, 3) * raw.new_tensor([1, -1, 1])
    )
    torch.testing.assert_close(
        angular, raw[:, 23 * history : 26 * history].reshape(2, history, 3) * raw.new_tensor([-1, 1, -1])
    )
    torch.testing.assert_close(command, raw[:, 46 * history :].reshape(2, history, 3) * raw.new_tensor([1, -1, -1]))
    torch.testing.assert_close(result[:, : 20 * history], raw[:, : 20 * history])
    torch.testing.assert_close(result[:, 26 * history : 46 * history], raw[:, 26 * history : 46 * history])
    torch.testing.assert_close(left.observations_to_policy(result), original)
    torch.testing.assert_close(HandAdapter("right", history).observations_to_policy(raw), original)
    torch.testing.assert_close(raw, original)
    assert result.dtype == raw.dtype
    actions = torch.linspace(-2, 2, 40).reshape(2, 20)
    torch.testing.assert_close(left.actions_from_policy(actions), actions)


def test_adapter_rejects_incorrect_shapes_and_side():
    with pytest.raises(ValueError, match="Unknown hand"):
        HandAdapter("other")
    with pytest.raises(ValueError, match="positive"):
        HandAdapter(history_length=0)
    with pytest.raises(ValueError, match="392"):
        HandAdapter("left").observations_to_policy(torch.zeros(2, 49))
    with pytest.raises(ValueError, match="20 actions"):
        HandAdapter().actions_from_policy(torch.zeros(2, 19))


@pytest.mark.parametrize("task", TASKS)
def test_reflected_model_produces_identical_canonical_actor_input_and_joint_motion(task):
    """Use actual native meshes, joint axes and body velocities, without physics."""
    right = TASKS[task](num_envs=1, play=True)
    left = play_env_cfg(right, "left")
    roots = {}
    observations = {}
    reflection = np.array([1, -1, 1])
    # An arbitrary tilted pose avoids testing only the nominal symmetry plane.
    root = np.array([0.2, -0.1, 0.15, 0.7, 0.2, -0.3, 0.6])
    root[3:] /= np.linalg.norm(root[3:])
    roots["right"], roots["left"] = root, mirror_root(root)
    for cfg in (right, left):
        model = cfg.scene.entities["robot"].spec_fn().compile()
        data = mujoco.MjData(model)
        default = np.array(list(cfg.scene.entities["robot"].init_state.joint_pos.values()))
        data.qpos[:7] = roots[cfg.hand_side]
        data.qpos[7:] = default + np.linspace(-0.06, 0.06, 20)
        data.qvel[6:] = np.linspace(-0.8, 0.8, 20)
        mujoco.mj_forward(model, data)
        rotation = data.xmat[model.body("right_palm_link").id].reshape(3, 3)
        omega = np.array([0.4, -0.2, 0.3])
        command = np.array([0.03, -0.02, 0.2])
        if cfg.hand_side == "left":
            omega *= -reflection
            command *= [1, -1, -1]
        observations[cfg.hand_side] = np.concatenate(
            (data.qpos[7:] - default, rotation.T @ [0, 0, -1], rotation.T @ omega, np.linspace(-1, 1, 20), command)
        )
        positions, velocities = [], []
        jac_pos, jac_rot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        for finger in range(1, 6):
            site = model.site(f"right_finger{finger}_tip").id
            positions.append(data.site_xpos[site].copy())
            mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site)
            velocities.append(jac_pos @ data.qvel)
        if cfg.hand_side == "right":
            right_positions, right_velocities = np.array(positions), np.array(velocities)
        else:
            # Upstream left/right CAD exports differ by a few micrometres.
            np.testing.assert_allclose(positions, right_positions * reflection, atol=5e-6, rtol=0)
            # Equal joint velocities/actions give reflected fingertip motion.
            np.testing.assert_allclose(velocities, right_velocities * reflection, atol=2e-6, rtol=0)
    adapted = HandAdapter("left", history_length=1).observations_to_policy(torch.tensor(observations["left"]))
    torch.testing.assert_close(adapted, torch.tensor(observations["right"]), atol=2e-6, rtol=0)
    reference = left.events["reset"].params["reference"]
    for term in left.rewards.values():
        if "offset" in term.params:
            assert term.params["offset"] == reference["frame_offset"]
    if "fallen" in left.terminations and "offset" in left.terminations["fallen"].params:
        assert left.terminations["fallen"].params["offset"] == reference["frame_offset"]


class InferenceEnv:
    """Only runner construction and checkpoint loading; no simulated steps."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.unwrapped = self
        self.num_envs = 2
        self.num_actions = 20
        self.device = "cpu"
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    def get_observations(self):
        if self.cfg.policy_variant == "dance":
            actor_dim, critic_dim = 584, 367
        elif self.cfg.policy_variant == "ok":
            actor_dim, critic_dim = 584, 185
        elif self.cfg.policy_variant in ("balance", "balance_v2", "balance_v3"):
            actor_dim, critic_dim = 1104, 279
        elif self.cfg.policy_variant in ("balance_v4", "balance_v5"):
            actor_dim, critic_dim = 69, 280
        else:
            actor_dim = 392
            critic_dim = 295 if "domain_state" in self.cfg.observations["critic"].terms else 96
        return TensorDict({"actor": torch.zeros(2, actor_dim), "critic": torch.zeros(2, critic_dim)}, batch_size=[2])

    def reset(self):
        return self.get_observations(), {}


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("hand", ["right", "left"])
def test_checkpoint_inference_preserves_weights_and_normalizer(tmp_path, task, hand, dance_motion_file):
    cfg = TASKS[task](num_envs=2, play=True)
    if cfg.policy_variant == "dance":
        cfg.commands["motion"].motion_file = str(dance_motion_file)
    profile = cfg.policy_variant if cfg.policy_variant in ("dance", "ok", "balance") else "walking"
    if cfg.policy_variant in ("balance_v2", "balance_v3", "balance_v4", "balance_v5"):
        profile = "balance"
    adapter = HandAdapter(hand, cfg.observations["actor"].history_length, profile)
    size = adapter.observation_size
    agent = load_rl_cfg(task)
    agent.actor.hidden_dims = agent.critic.hidden_dims = (16, 8)
    original = HandOnPolicyRunner(InferenceEnv(cfg), asdict(agent))
    actor = original.alg.get_policy()
    actor.obs_normalizer.update(torch.randn(12, size) + 0.6)
    actor.eval()
    checkpoint = tmp_path / "model.pt"
    original.save(str(checkpoint))
    digest = file_sha256(checkpoint)
    runtime = HandPlaybackRunner(InferenceEnv(play_env_cfg(cfg, hand)), asdict(agent), cfg)
    runtime.load(str(checkpoint), load_cfg={"actor": True})
    policy = runtime.get_inference_policy()
    raw = torch.randn(2, size)
    before = {key: value.clone() for key, value in runtime.alg.get_policy().state_dict().items()}
    # The adapter is involutive; these two physical inputs represent one state.
    physical = adapter.observations_to_policy(raw)
    for step in range(3):
        runtime.env.episode_length_buf[:] = step
        if step == 2:
            runtime.env.episode_length_buf[0] = 0
        with torch.inference_mode():
            actor.reset(runtime.env.episode_length_buf == 0)
            expected = actor(TensorDict({"actor": raw}, batch_size=[2]))
        actual = policy(TensorDict({"actor": physical}, batch_size=[2]))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert not actual.requires_grad
        if actor.is_recurrent:
            if step == 0:
                first = actual.clone()
            elif step == 2:
                torch.testing.assert_close(first[0], actual[0])
                assert not torch.allclose(first[1], actual[1])
    for key, value in runtime.alg.get_policy().state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)
    assert file_sha256(checkpoint) == digest
    with pytest.raises(RuntimeError, match="inference-only"):
        runtime.learn(1)


def test_frozen_tensor_policy_has_no_trainable_parameters():
    actor = torch.nn.Sequential(torch.nn.Linear(392, 20))
    frozen = AdaptedHandPolicy(actor, HandAdapter("left"))
    assert not frozen.training and not frozen.actor.training
    assert not any(parameter.requires_grad for parameter in frozen.parameters())
    assert not frozen(torch.zeros(2, 392)).requires_grad


def test_playback_validates_physical_and_canonical_interfaces(tmp_path):
    cfg = TASKS["WujiHand2-Flat"](num_envs=2, play=True)
    agent = asdict(load_rl_cfg("WujiHand2-Flat"))
    physical = play_env_cfg(cfg, "left")
    physical.actions["joint_pos"].scale *= 2
    with pytest.raises(ValueError, match="actions"):
        HandPlaybackRunner(InferenceEnv(physical), agent, cfg)
    altered = TASKS["WujiHand2-Flat"](num_envs=2, play=True)
    robot = altered.scene.entities["robot"]
    robot.init_state.pos = (*robot.init_state.pos[:2], robot.init_state.pos[2] + 0.01)
    original = HandOnPolicyRunner(InferenceEnv(altered), asdict(load_rl_cfg("WujiHand2-Flat")))
    checkpoint = tmp_path / "altered.pt"
    original.save(str(checkpoint))
    runtime = HandPlaybackRunner(InferenceEnv(play_env_cfg(cfg, "left")), agent, cfg)
    with pytest.raises(ValueError, match="root_pose"):
        runtime.load(str(checkpoint), load_cfg={"actor": True})
    # Left-trained checkpoints stay incompatible even if their tensor sizes match.
    original.interface = policy_interface(runtime.env.cfg)
    original.save(str(checkpoint))
    with pytest.raises(ValueError, match="assets_sha256"):
        runtime.load(str(checkpoint), load_cfg={"actor": True})


def test_training_runner_rejects_left_environment_and_closes_it():
    cfg = play_env_cfg(TASKS["WujiHand2-Flat"](num_envs=2, play=True), "left")
    closed = []
    env = InferenceEnv(cfg)
    env.close = lambda: closed.append(True)
    runner = HandOnPolicyRunner(env, asdict(load_rl_cfg("WujiHand2-Flat")))
    with pytest.raises(ValueError, match="trained on the right"):
        runner.learn(1)
    assert closed


def test_compatible_actor_transfer_keeps_global_clock_and_starts_a_fresh_critic(tmp_path):
    base_cfg = TASKS["WujiHand2-Flat"](num_envs=2)
    base_agent = load_rl_cfg("WujiHand2-Flat")
    base_agent.actor.hidden_dims = base_agent.critic.hidden_dims = (16, 8)
    source = HandOnPolicyRunner(InferenceEnv(base_cfg), asdict(base_agent))
    source.env.common_step_counter = 192_000
    source.current_learning_iteration = 8000
    source.alg.get_policy().obs_normalizer.update(torch.randn(12, 392) + 0.6)
    checkpoint = tmp_path / "baseline.pt"
    source.save(str(checkpoint))

    cfg = TASKS["WujiHand2-Flat"](num_envs=2)
    agent = load_rl_cfg("WujiHand2-Flat")
    agent.actor.hidden_dims = (16, 8)
    agent.critic.hidden_dims = (32, 16)
    agent.initial_checkpoint = str(checkpoint)
    agent.initial_checkpoint_mode = "finetune"
    target = HandOnPolicyRunner(InferenceEnv(cfg), asdict(agent))
    for key, value in source.alg.get_policy().state_dict().items():
        torch.testing.assert_close(value, target.alg.get_policy().state_dict()[key], atol=0, rtol=0)
    assert target.initialization_mode == "finetune"
    assert target.current_learning_iteration == 0
    assert target.env.common_step_counter == 192_000
    assert target.env.randomization_state.origin_step == 0
    assert target.env.randomization_state.level == 1
    assert not target.alg.optimizer.state
    assert target.alg.critic.obs_normalizer.count == 0
    assert target.alg.get_policy().obs_normalizer.until != 0
    with pytest.raises(ValueError, match="critic is incompatible"):
        target.load(str(checkpoint))
