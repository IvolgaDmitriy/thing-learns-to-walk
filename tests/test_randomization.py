"""Check combined disturbance lifetimes, reset isolation and policy compatibility."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from mjlab.managers import EventTermCfg, SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.common.disturbances import PalmDisturbances, WrenchPulseCfg
from thing_learns_to_walk.common.env_cfg import RandomizationCfg
from thing_learns_to_walk.common.schedule import randomization_state
from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg
from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec


def disturbances():
    class Palm:
        force = torch.zeros(2, 1, 3)
        torque = torch.zeros_like(force)
        writes = 0

        def write_external_wrench_to_sim(self, forces, torques, env_ids=None, body_ids=None):
            assert body_ids == [0]
            ids = slice(None) if env_ids is None else env_ids
            self.force[ids] = forces
            self.torque[ids] = torques
            self.writes += 1

    palm = Palm()
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=0.02, scene={"robot": palm}, extras={})
    params = {
        "asset_cfg": SceneEntityCfg("robot", body_ids=[0]),
        "push": WrenchPulseCfg(
            force_range=((1.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
            torque_range=((0.1, 0.1), (0.0, 0.0), (0.0, 0.0)),
            duration_s=(0.04, 0.04),
            cooldown_s=(0.06, 0.06),
        ),
        "load": WrenchPulseCfg(
            force_range=((0.0, 0.0), (0.0, 0.0), (-2.0, -2.0)),
            torque_range=((0.0, 0.0), (0.2, 0.2), (0.3, 0.3)),
            duration_s=(0.1, 0.1),
            cooldown_s=(0.02, 0.02),
        ),
    }
    term = PalmDisturbances(EventTermCfg(func=PalmDisturbances, mode="step", params=params), env)
    return env, palm, params, term


def test_push_and_load_sum_without_accumulating_and_expire_into_full_off_time():
    env, palm, params, term = disturbances()
    # Load starts first. The push overlaps it, expires, then remains off for 60 ms.
    expected = [(0, -2), (0, -2), (1, -2), (1, -2), (0, -2), (0, 0), (0, -2), (1, -2)]
    for step, (push, load) in enumerate(expected, start=1):
        term(env, None, **params)
        force = torch.tensor([[float(push), 0.0, float(load)]]).repeat(2, 1)
        torque = torch.tensor([[push * 0.1, -load * 0.1, -load * 0.15]]).repeat(2, 1)
        torch.testing.assert_close(palm.force[:, 0], force)
        torch.testing.assert_close(palm.torque[:, 0], torque)
        assert palm.writes == step


def test_partial_reset_clears_both_pulses_without_affecting_another_world():
    env, palm, params, term = disturbances()
    for _ in range(3):
        term(env, None, **params)
    before = [value.clone() for value in (palm.force, palm.torque, term.push.remaining, term.load.remaining)]
    term.reset(torch.tensor([0]))
    assert not palm.force[0].any() and not palm.torque[0].any()
    assert term.push.remaining[0] == term.load.remaining[0] == 0
    for value, old in zip((palm.force, palm.torque, term.push.remaining, term.load.remaining), before, strict=True):
        torch.testing.assert_close(value[1], old[1])
    term(env, None, **params)
    assert palm.force[0, 0, 0] == 0
    assert palm.force[1, 0, 0] == 1
    term.reset()
    assert not palm.force.any() and not palm.torque.any()


def test_pulse_clocks_and_samples_are_independent_between_worlds():
    torch.manual_seed(42)
    env, _, params, _ = disturbances()
    env.num_envs = 64
    params["push"] = replace(params["push"], cooldown_s=(0.02, 0.2), duration_s=(0.04, 0.12))
    term = PalmDisturbances(EventTermCfg(func=PalmDisturbances, mode="step", params=params), env)
    assert term.push.cooldown.unique().numel() > 1
    # Tick the scheduler without writing through the two-world mock palm.
    term.push.step(0.1)
    assert (term.push.remaining > 0).any() and (term.push.remaining == 0).any()


@pytest.mark.parametrize("task", ["WujiHand2-Baseline", "WujiHand2-Flat"])
def test_current_tasks_share_all_training_randomizations_and_keep_nominal_playback(task):
    train = load_env_cfg(task)
    play = load_env_cfg(task, play=True)
    baseline = load_env_cfg("WujiHand2-Baseline")
    assert set(play.events) == {"reset"}
    expected = {
        "randomization_state",
        "palm_inertia",
        "contact_friction",
        "motor_gains",
        "motor_effort",
        "motor_delay",
        "reset",
        "palm_disturbances",
    }
    expected -= {"motor_delay", "palm_disturbances"}
    expected.add("inertial_parameters")
    assert set(train.events) == expected
    assert baseline.randomization_profile == "paper"
    validate_interface(policy_interface(play), policy_interface(train))
    motor = train.scene.entities["robot"].articulation.actuators[0]
    nominal_motor = play.scene.entities["robot"].articulation.actuators[0]
    assert type(motor) is type(nominal_motor)
    assert motor.cutoff_hz == nominal_motor.cutoff_hz == 3
    assert (nominal_motor.delay_min_lag, nominal_motor.delay_max_lag) == (4, 4)
    assert (motor.delay_min_lag, motor.delay_max_lag) == (4, 4)
    assert motor.delay_hold_prob == 0
    assert train.randomization.mode == "curriculum" and play.randomization.mode == "off"
    # The public task registry must select the complete scratch-training pipeline.
    agent = load_rl_cfg(task)
    assert agent.initial_checkpoint is None and not agent.resume
    assert not getattr(agent, "freeze_actor_normalizer", False)
    assert agent.algorithm.learning_rate == 1e-3 and agent.algorithm.schedule == "adaptive"
    assert [train.randomization.level(step) for step in (0, 191_999, 192_000, 312_000)] == [0, 0, 1, 1]
    for observation in train.observations.values():
        assert all(term.delay_max_lag == 0 for term in observation.terms.values())


def test_bias_is_held_per_episode_and_resampled_without_random_walk_or_cross_world_reset():
    cfg = baseline_env_cfg(randomization_profile="full")
    cfg.randomization.mode = "fixed"
    cfg.randomization.nominal_fraction = 0
    env = SimpleNamespace(cfg=cfg, num_envs=4, device="cpu", common_step_counter=0)
    state = randomization_state(env)
    state.sample(torch.arange(4))
    first = state.gyro_bias.clone()
    for _ in range(100):
        state.sample(torch.tensor([0]))
        value = state.gyro_bias
        assert value.abs().max() <= 0.005
        torch.testing.assert_close(value[1:], first[1:])
    assert not torch.equal(value[0], first[0])


def test_schedule_stage_origin_and_nominal_cohort():
    cfg = baseline_env_cfg(randomization_profile="full")
    cfg.randomization = RandomizationCfg(initial_level=0.1, warmup_steps=24, ramp_steps=48, nominal_fraction=0.25)
    assert [cfg.randomization.level(t) for t in (0, 24, 48, 72, 100)] == pytest.approx([0.1, 0.1, 0.55, 1, 1])
    env = SimpleNamespace(cfg=cfg, num_envs=1000, device="cpu", common_step_counter=120_000)
    state = randomization_state(env)
    state.origin_step = 120_000
    assert state.level == 0.1
    env.common_step_counter += 48
    state.sample(torch.arange(env.num_envs))
    nominal = state.levels == 0
    assert 0.18 < nominal.float().mean() < 0.32
    assert not state.joint_bias[nominal].any()
    assert (state.joint_bias[~nominal].abs() <= 0.005 * 0.55).all()
    saved = state.state_dict()
    del env.randomization_state
    restored = randomization_state(env)
    restored.load_state_dict(saved)
    assert restored.level == pytest.approx(0.55)
    with pytest.raises(ValueError, match="origin"):
        restored.load_state_dict({"origin_step": env.common_step_counter + 1})


def test_nominal_worlds_have_no_pulses_and_active_wrench_is_held_at_its_sampled_strength():
    env, palm, params, term = disturbances()
    env.randomization_state = SimpleNamespace(
        levels=torch.tensor([0.0, 0.25]), cfg=SimpleNamespace(disturbance_scale=1)
    )
    idle_cooldown = term.push.cooldown[0].clone()
    for _ in range(3):
        term(env, None, **params)
    torch.testing.assert_close(palm.force[:, 0], torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.0, -0.5]]))
    assert term.push.cooldown[0] == idle_cooldown
    env.randomization_state.levels[1] = 0.75
    term(env, None, **params)
    torch.testing.assert_close(palm.force[1, 0], torch.tensor([0.25, 0.0, -0.5]))


def test_delay_envelope_cannot_hide_changed_nominal_timing_or_motor_filter():
    cfg = baseline_env_cfg(randomization_profile="full")
    expected = policy_interface(cfg)
    cfg.nominal_motor_delay_steps = 5
    with pytest.raises(ValueError, match="actuators"):
        validate_interface(expected, policy_interface(cfg))
    cfg.nominal_motor_delay_steps = 4
    cfg.scene.entities["robot"].articulation.actuators[0].cutoff_hz = 4
    with pytest.raises(ValueError, match="actuators"):
        validate_interface(expected, policy_interface(cfg))
    cfg.scene.entities["robot"].articulation.actuators[0].delay_min_lag = 5
    with pytest.raises(ValueError, match="Nominal motor delay"):
        policy_interface(cfg)


def test_palm_inertial_randomization_is_physical_and_never_accumulates_across_resets():
    model = floating_hand_spec().compile()
    fields = ("body_mass", "body_ipos", "body_inertia", "body_iquat")
    defaults = {name: torch.tensor(getattr(model, name).copy(), dtype=torch.float32) for name in fields}
    values = {name: value[None].repeat(2, *([1] * value.ndim)) for name, value in defaults.items()}
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        cfg=baseline_env_cfg(randomization_profile="full"),
        common_step_counter=0,
        scene={
            "robot": SimpleNamespace(indexing=SimpleNamespace(body_ids=torch.arange(model.nbody, dtype=torch.int32)))
        },
        sim=SimpleNamespace(
            model=SimpleNamespace(**values),
            get_default_field=defaults.__getitem__,
            per_world_default_fields=set(),
        ),
    )
    env.cfg.randomization.mode = "fixed"
    env.cfg.randomization.nominal_fraction = 0
    randomization_state(env).sample(torch.arange(2))
    event = baseline_env_cfg(randomization_profile="full").events["palm_inertia"]
    palm = model.body("right_palm_link").id
    event.params["asset_cfg"].body_ids = [palm]
    for _ in range(30):
        event.func(env, torch.tensor([0]), **event.params)
        assert defaults["body_mass"][palm] <= values["body_mass"][0, palm] <= 1.35 * defaults["body_mass"][palm]
        moments = values["body_inertia"][0, palm]
        assert (moments > 0).all()
        assert 2 * moments.max() <= moments.sum() + 1e-9
        for name in fields:
            torch.testing.assert_close(values[name][1], defaults[name])
        delta = values["body_ipos"][0, palm] - defaults["body_ipos"][palm]
        assert (delta.abs() <= torch.tensor([0.01, 0.015, 0.01]) + 1e-7).all()
    # Returning a randomized world to the nominal cohort restores exact defaults.
    env.randomization_state.levels[0] = 0
    event.func(env, torch.tensor([0]), **event.params)
    for name in fields:
        torch.testing.assert_close(values[name][0], defaults[name])
