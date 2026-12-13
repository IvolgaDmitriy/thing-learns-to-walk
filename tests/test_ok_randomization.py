"""OK training schedule, nominal mass and randomized physical properties."""

import copy

import mujoco
import numpy as np
import pytest
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from thing_learns_to_walk.common.schedule import randomization_state
from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec
from thing_learns_to_walk.tasks.ok.env_cfg import ok_env_cfg
from thing_learns_to_walk.tasks.ok.randomization import randomization_snapshot
from thing_learns_to_walk.tasks.ok.rl_cfg import ok_ppo_cfg


def test_ok_randomization_schedule():
    cfg = ok_env_cfg(1)
    agent = ok_ppo_cfg()
    assert agent.num_steps_per_env == 24 and agent.max_iterations == 8000
    steps = [0, 2999, 3000, 3250, 3500, 3999, 4000, 7999, 8000]
    levels = [cfg.randomization.level(i * agent.num_steps_per_env) for i in steps]
    assert levels == pytest.approx([0, 0, 0, 0.25, 0.5, 0.999, 1, 1, 1])
    assert cfg.randomization.nominal_fraction == 0.1
    assert list(cfg.events) == [
        "randomization_state",
        "palm_inertia",
        "contact_friction",
        "motor_gains",
        "motor_effort",
        "reset",
    ]
    assert cfg.events["motor_effort"].params["effort_limit_range"] == (0.8, 1.0)
    assert "randomization" in cfg.curriculum


def test_physical_dr_keeps_nominal_actor_critic_and_controller_interfaces():
    train = ok_env_cfg(1)
    play = ok_env_cfg(1, play=True)
    validate_interface(policy_interface(play), policy_interface(train))
    assert list(train.observations["critic"].terms) == list(play.observations["critic"].terms)
    assert set(play.events) == {"reset"} and not play.curriculum
    assert play.randomization.mode == "off"
    assert train.scene.entities["robot"].articulation.actuators == play.scene.entities["robot"].articulation.actuators
    assert not train.imu.enabled
    expected = policy_interface(train)
    train.randomization.mode = "fixed"
    train.randomization.final_level = 0.5
    validate_interface(expected, policy_interface(train))


@pytest.mark.gpu
def test_native_dr_changes_at_reset_respects_caps_and_restores_nominal_without_accumulation():
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        pytest.skip("Torch and Warp CUDA required")
    cfg = ok_env_cfg(32)
    cfg.commands["motion"].debug_vis = False
    cfg.commands["motion"].reset_mode = "start"
    cfg.randomization.nominal_fraction = 0
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1)
        model = env.sim.model
        robot = env.scene["robot"]
        palm = robot.indexing.root_body_id
        controls = robot.indexing.ctrl_ids
        state = randomization_state(env)
        fields = (
            "body_mass",
            "body_ipos",
            "body_inertia",
            "geom_friction",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_forcerange",
            "jnt_actfrcrange",
        )

        def all_nominal():
            for name in fields:
                value = getattr(model, name)[:]
                torch.testing.assert_close(value, env.sim.get_default_field(name).expand_as(value), rtol=0, atol=1e-7)

        for step in (0, 71_999, 72_000):
            env.common_step_counter = step
            wrapped.reset()
            assert not state.levels.any()
            all_nominal()
        env.common_step_counter = 84_000
        wrapped.reset()
        torch.testing.assert_close(state.levels, torch.full_like(state.levels, 0.5))
        env.common_step_counter = 96_000
        wrapped.reset()
        torch.testing.assert_close(state.levels, torch.ones_like(state.levels))
        defaults = env.sim.get_default_field
        mass = model.body_mass[:, palm] / defaults("body_mass")[palm]
        assert mass.unique().numel() > 10
        com = model.body_ipos[:, palm] - defaults("body_ipos")[palm]
        assert com.abs().max() <= 0.025 + 1e-7
        inertia = model.body_inertia[:, palm] / defaults("body_inertia")[palm]
        torch.testing.assert_close(inertia, mass[:, None].expand_as(inertia))
        for name, column in (("actuator_gainprm", 0), ("actuator_biasprm", 2)):
            ratio = getattr(model, name)[:, controls, column] / defaults(name)[controls, column]
            assert ratio.min() >= 0.78 - 1e-6 and ratio.max() <= 1.22 + 1e-6
        cap = model.actuator_forcerange[:, controls] / defaults("actuator_forcerange")[controls]
        assert cap.min() >= 0.8 - 1e-6 and cap.max() <= 1 + 1e-6
        before = {name: getattr(model, name)[1:].clone() for name in fields}
        env._reset_idx(torch.tensor([0], device=env.device))
        for name in fields:
            torch.testing.assert_close(getattr(model, name)[1:], before[name], rtol=0, atol=0)
        snapshot = randomization_snapshot(env)
        assert snapshot["level_by_env"] == [1] * env.num_envs
        assert len(snapshot["palm_mass_kg"]) == env.num_envs
        with torch.no_grad():
            for _ in range(10):
                obs, reward, _, _ = wrapped.step(torch.zeros(32, 20, device=env.device))
                assert torch.isfinite(reward).all() and torch.isfinite(obs["actor"]).all()
                assert obs["actor"].shape == (32, 584) and obs["critic"].shape == (32, 185)
        cfg.randomization.mode = "off"
        wrapped.reset()
        all_nominal()
        assert env.sim.data.qpos.is_cuda and env.sim.wp_data.qpos.device.is_cuda
    finally:
        env.close()


def test_checkpoint_clock_continues_the_dr_schedule_without_a_second_warmup():
    from types import SimpleNamespace

    cfg = ok_env_cfg(1)
    env = SimpleNamespace(cfg=cfg, num_envs=1, device="cpu", common_step_counter=84_000)
    state = randomization_state(env)
    saved = copy.deepcopy(state.state_dict())
    assert state.level == 0.5
    del env.randomization_state
    restored = randomization_state(env)
    restored.load_state_dict(saved)
    assert restored.level == 0.5
    env.common_step_counter = 96_000
    assert restored.level == 1


@pytest.mark.parametrize("side", ("right", "left"))
def test_nominal_mass_scaling_preserves_mount_and_contact_model(side):
    new = play_env_cfg(ok_env_cfg(1, play=True), side)
    before = floating_hand_spec(hand_side=side, friction=0.88).compile()
    after = new.scene.entities["robot"].spec_fn().compile()
    assert before.body_mass.sum() == pytest.approx(0.6878)
    assert after.body_mass.sum() == pytest.approx(0.868)
    assert after.body("right_mount").mass[0] == pytest.approx(0.069)
    ratio = (0.868 - 0.069) / (0.6878 - 0.069)
    ids = [i for i in range(after.nbody) if after.body_mass[i] > 0 and after.body(i).name != "right_mount"]
    np.testing.assert_allclose(after.body_mass[ids] / before.body_mass[ids], ratio)
    np.testing.assert_allclose(after.body_inertia[ids] / before.body_inertia[ids], ratio)
    for field in ("body_pos", "body_ipos", "geom_pos", "geom_size", "geom_friction", "geom_solref", "geom_solimp"):
        np.testing.assert_array_equal(getattr(before, field), getattr(after, field))


@pytest.mark.gpu
def test_whole_hand_dr_ranges_partial_reset_inertia_and_exact_nominal_restore():
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        pytest.skip("Torch and Warp CUDA required")
    cfg = ok_env_cfg(64)
    cfg.commands["motion"].reset_mode = "start"
    cfg.commands["motion"].debug_vis = False
    cfg.randomization.mode = "fixed"
    cfg.randomization.nominal_fraction = 0
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1)
        wrapped.reset()
        robot, model = env.scene["robot"], env.sim.model
        bodies = robot.indexing.body_ids
        masses = model.body_mass[:, bodies]
        totals = masses.sum(-1)
        assert totals.min() >= 0.6944 - 1e-6 and totals.max() <= 1.0416 + 1e-6
        assert totals.max() - totals.min() > 0.25
        mount = robot.indexing.body_ids[robot.find_bodies("right_mount")[0]]
        torch.testing.assert_close(model.body_mass[:, mount], torch.full((64, 1), 0.069, device=env.device))
        inertia = model.body_inertia[:, bodies]
        assert (inertia > 0).all()
        assert (2 * inertia.amax(-1) <= inertia.sum(-1) + 1e-10).all()
        ratio = masses / env.sim.get_default_field("body_mass")[bodies]
        expected = env.sim.get_default_field("body_inertia")[bodies] * ratio[..., None]
        torch.testing.assert_close(inertia, expected)
        com = model.body_ipos[:, bodies] - env.sim.get_default_field("body_ipos")[bodies]
        palm = bodies == robot.indexing.root_body_id
        assert com[:, palm].abs().max() <= 0.025 + 1e-7
        assert com[:, palm].abs().max() > 0.023
        assert com[:, ~palm].abs().max() <= 0.005 + 1e-7
        fields = ("body_mass", "body_ipos", "body_inertia")
        before = {name: getattr(model, name)[1:].clone() for name in fields}
        env._reset_idx(torch.tensor([0], device=env.device))
        for name in fields:
            torch.testing.assert_close(getattr(model, name)[1:], before[name], rtol=0, atol=0)
        assert len(randomization_snapshot(env)["total_mass_kg"]) == 64
        for _ in range(12):
            obs, reward, _, _ = wrapped.step(torch.zeros(64, 20, device=env.device))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
            assert obs["actor"].shape == (64, 584) and obs["critic"].shape == (64, 185)
        cfg.randomization.mode = "off"
        wrapped.reset()
        for name in fields:
            actual = getattr(model, name)[:]
            torch.testing.assert_close(actual, env.sim.get_default_field(name).expand_as(actual), rtol=0, atol=0)
        assert env.sim.data.qpos.is_cuda and env.sim.wp_data.qpos.device.is_cuda
    finally:
        env.close()


@pytest.mark.gpu
def test_mat_samples_asymmetric_contacts_and_rise_resets_then_restores_nominal():
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        pytest.skip("Torch and Warp CUDA required")
    cfg = ok_env_cfg(128)
    cfg.randomization.mode = "fixed"
    cfg.randomization.nominal_fraction = 0
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=1)
        command = env.command_manager.get_term("motion")
        counts = torch.zeros(3, device=env.device)
        for _ in range(8):
            wrapper.reset()
            counts[0] += (command.time_steps == 0).sum()
            counts[1] += (command.time_steps == command.motion.time_step_total - 1).sum()
            counts[2] += env.num_envs
        assert 0.73 < counts[0] / counts[2] < 0.87
        assert 0.02 < counts[1] / counts[2] < 0.09
        model, robot = env.sim.model, env.scene["robot"]
        geoms = robot.indexing.geom_ids
        default = env.sim.get_default_field
        coefficients = []
        for prefix, bounds in [(f"right_finger{i}", (0.25, 1.8)) for i in range(1, 6)] + [
            ("right_palm", (0.25, 1.8)),
            ("right_mount", (0.15, 1.5)),
        ]:
            ids = robot.indexing.geom_ids[robot.find_geoms(f"{prefix}.*(?:_col|collision)")[0]]
            values = model.geom_friction[:, ids, 0]
            assert values.min() >= bounds[0] - 1e-6 and values.max() <= bounds[1] + 1e-6
            torch.testing.assert_close(values, values[:, :1].expand_as(values))
            coefficients.append(values[:, 0])
        coefficients = torch.stack(coefficients, -1)
        assert (coefficients.std(-1) > 0.1).float().mean() > 0.9
        assert model.geom_solref[:, geoms, 0].min() >= 0.008 - 1e-7
        assert model.geom_solref[:, geoms, 0].max() <= 0.025 + 1e-7
        assert model.geom_solref[:, geoms, 0].std() > 0.003
        palm = robot.indexing.root_body_id
        delta = model.body_ipos[:, palm] - default("body_ipos")[palm]
        assert delta.abs().max() <= 0.025 + 1e-7 and delta.abs().max() > 0.024
        fields = ("body_mass", "body_ipos", "body_inertia", "geom_friction", "geom_solref")
        previous = {name: getattr(model, name)[1:].clone() for name in fields}
        env._reset_idx(torch.tensor([0], device=env.device))
        for name in fields:
            torch.testing.assert_close(getattr(model, name)[1:], previous[name], rtol=0, atol=0)
        assert len(randomization_snapshot(env)["geom_solref"]) == env.num_envs
        command.cfg.sampling_mode = command.cfg.reset_mode = "start"
        wrapper.reset()
        for _ in range(25):
            obs, reward, _, _ = wrapper.step(torch.zeros(env.num_envs, 20, device=env.device))
            assert torch.isfinite(reward).all() and torch.isfinite(obs["actor"]).all()
        # Verify the effective contact in native MuJoCo, rather than only the
        # sampled geom values: a 0.2 hand coefficient must beat the 0.8 plane.
        native = env.sim.mj_model
        data = mujoco.MjData(native)
        data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        data.qpos[2] -= 0.01
        ids = geoms.cpu().numpy()
        native.geom_friction[ids, 0] = 0.2
        mujoco.mj_forward(native, data)
        table = native.geom("table").id
        contacts = [c for c in data.contact if table in c.geom]
        assert contacts
        for contact in contacts:
            assert contact.friction[0] == pytest.approx(0.2)
        cfg.randomization.mode = "off"
        wrapper.reset()
        assert not randomization_state(env).levels.any()
        for name in fields:
            value = getattr(model, name)[:]
            torch.testing.assert_close(value, default(name).expand_as(value), rtol=0, atol=1e-7)
    finally:
        env.close()
