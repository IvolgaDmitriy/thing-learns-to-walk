# SPDX-License-Identifier: MIT
"""Shared physical DR and an optional broader experimental profile."""

import math
from dataclasses import fields

import torch
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, MetricsTermCfg, ObservationTermCfg, SceneEntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

from .disturbances import PalmDisturbances, WrenchPulseCfg
from .env_cfg import RandomizedHandEnvCfg
from .metrics import locomotion_metric
from .observations import angular_velocity_with_bias, gravity_with_bias, joint_pos_with_bias
from .schedule import prepare_randomization, randomization_curriculum, randomization_state


def _groups(env, env_ids, group):
    state = randomization_state(env)
    strength = state.level * getattr(state.cfg, f"{group}_scale")
    if strength == 0:
        return ((env_ids, 0.0),)
    randomized = state.levels[env_ids] > 0
    return ((env_ids[~randomized], 0.0), (env_ids[randomized], strength))


def _scaled(bounds, level, nominal=0.0):
    return tuple(nominal + level * (value - nominal) for value in bounds)


@requires_model_fields(*dr.pseudo_inertia.model_fields, recompute=RecomputeLevel.set_const)
def randomize_palm_inertia(env, env_ids, asset_cfg, alpha_range, t1_range, t2_range, t3_range):
    for ids, level in _groups(env, env_ids, "inertia"):
        if not len(ids):
            continue
        if level == 0:
            bodies = env.scene[asset_cfg.name].indexing.body_ids[asset_cfg.body_ids]
            for name in ("body_mass", "body_ipos", "body_inertia", "body_iquat"):
                getattr(env.sim.model, name)[ids[:, None], bodies] = env.sim.get_default_field(name)[bodies]
        else:
            dr.pseudo_inertia(
                env,
                ids,
                asset_cfg=asset_cfg,
                alpha_range=_scaled(alpha_range, level),
                t1_range=_scaled(t1_range, level),
                t2_range=_scaled(t2_range, level),
                t3_range=_scaled(t3_range, level),
            )


@requires_model_fields("body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_palm_mass_com(env, env_ids, asset_cfg, mass_range, com_range):
    """Uniform density scaling and CoM translation relative to nominal palm data."""
    bodies = env.scene[asset_cfg.name].indexing.body_ids[asset_cfg.body_ids]
    default = env.sim.get_default_field
    for ids, level in _groups(env, env_ids, "inertia"):
        if not len(ids):
            continue
        scale = torch.empty(len(ids), len(bodies), device=env.device).uniform_(*_scaled(mass_range, level, 1.0))
        delta = torch.empty(len(ids), len(bodies), 3, device=env.device).uniform_(*_scaled(com_range, level))
        env.sim.model.body_mass[ids[:, None], bodies] = default("body_mass")[bodies] * scale
        env.sim.model.body_inertia[ids[:, None], bodies] = default("body_inertia")[bodies] * scale[..., None]
        env.sim.model.body_ipos[ids[:, None], bodies] = default("body_ipos")[bodies] + delta


@requires_model_fields(*dr.geom_friction.model_fields)
def randomize_friction(env, env_ids, asset_cfg, ranges, shared_random=True):
    for ids, level in _groups(env, env_ids, "friction"):
        if len(ids):
            dr.geom_friction(
                env, ids, asset_cfg=asset_cfg, ranges=_scaled(ranges, level, 0.88), shared_random=shared_random
            )


@requires_model_fields(*dr.pd_gains.model_fields)
def randomize_gains(env, env_ids, kp_range, kd_range):
    for ids, level in _groups(env, env_ids, "motor"):
        if len(ids):
            dr.pd_gains(env, ids, kp_range=_scaled(kp_range, level, 1.0), kd_range=_scaled(kd_range, level, 1.0))


@requires_model_fields(*dr.effort_limits.model_fields)
def randomize_effort(env, env_ids, effort_limit_range):
    for ids, level in _groups(env, env_ids, "motor"):
        if len(ids):
            dr.effort_limits(env, ids, effort_limit_range=_scaled(effort_limit_range, level, 1.0))


@requires_model_fields("body_ipos", recompute=RecomputeLevel.set_const)
def randomize_payload_com(env, env_ids, asset_cfg):
    """80 g payload: horizontal +/-10 mm, vertical +/-15 mm in nominal V."""
    body = env.scene[asset_cfg.name].indexing.body_ids[asset_cfg.body_ids[0]]
    nominal = env.sim.get_default_field("body_ipos")[body]
    offset = torch.tensor(env.cfg.stance_frame_offset, device=env.device)
    bounds = torch.tensor((0.01, 0.01, 0.015), device=env.device)
    for ids, level in _groups(env, env_ids, "inertia"):
        if len(ids):
            delta = (torch.rand(len(ids), 3, device=env.device) * 2 - 1) * bounds * level
            env.sim.model.body_ipos[ids, body] = nominal + quat_apply(offset.expand(len(ids), 4), delta)


def randomize_motor_delay(env, env_ids):
    """Hold one sampled transport lag per episode; feedback is never delayed."""
    state = randomization_state(env)
    nominal = env.cfg.nominal_motor_delay_steps
    scale = state.levels[env_ids] * state.cfg.delay_scale
    for motor in env.scene["robot"].actuators:
        full = torch.randint(motor.cfg.delay_min_lag, motor.cfg.delay_max_lag + 1, (len(env_ids),), device=env.device)
        desired = nominal + (full - nominal) * scale
        low = desired.floor()
        # Stochastic rounding keeps low-intensity delay DR meaningful at 5 ms resolution.
        lags = low + (torch.rand_like(desired) < desired - low)
        motor.set_lags(lags.long(), env_ids)
        state.delays[env_ids] = lags


def reset_randomized_stance(
    env,
    env_ids,
    joint_noise=0.015,
    yaw_range=math.pi,
    reference=None,
    *,
    position_range,
    tilt_range,
):
    """Perturb the settled stance, with tilt around heading axes and yaw around world Z."""
    from thing_learns_to_walk.tasks.baseline.locomotion import reset_stance

    reset_stance(env, env_ids, joint_noise=0, yaw_range=0, reference=reference)
    state_dr = randomization_state(env)
    scale = state_dr.levels[env_ids, None] * state_dr.cfg.pose_scale
    robot = env.scene["robot"]
    q = robot.data.joint_pos[env_ids].clone()
    q += torch.empty_like(q).uniform_(-joint_noise, joint_noise) * scale
    limits = robot.data.joint_pos_limits[env_ids]
    robot.write_joint_state_to_sim(q.clamp(limits[..., 0], limits[..., 1]), torch.zeros_like(q), env_ids=env_ids)
    state = robot.data.default_root_state[env_ids].clone()
    bounds = torch.tensor(position_range, device=env.device)
    state[:, :3] += (
        env.scene.env_origins[env_ids]
        + (bounds[:, 0] + torch.rand_like(state[:, :3]) * (bounds[:, 1] - bounds[:, 0])) * scale
    )
    tilt = torch.empty(len(env_ids), 2, device=env.device).uniform_(*tilt_range) * scale
    yaw = torch.empty(len(env_ids), device=env.device).uniform_(-yaw_range, yaw_range) * scale[:, 0]
    zero = torch.zeros_like(yaw)
    delta = quat_mul(quat_from_euler_xyz(zero, zero, yaw), quat_from_euler_xyz(tilt[:, 0], tilt[:, 1], zero))
    state[:, 3:7] = quat_mul(delta, state[:, 3:7])
    robot.write_root_state_to_sim(state, env_ids=env_ids)


def apply_domain_randomization(cfg, play=False, *, profile="full"):
    """Preserve the nominal task and actor interface; perturb only training instances.

    Ranges are an initial combined recipe, not a calibration of this Hand 2.
    Friction and gain envelopes follow Fingers as Legs, Table III.
    """
    if profile not in ("paper", "full") or isinstance(cfg, RandomizedHandEnvCfg):
        raise ValueError("Apply one paper or full randomization profile to a fresh baseline")
    full = profile == "full"
    cfg = RandomizedHandEnvCfg(**{item.name: getattr(cfg, item.name) for item in fields(cfg)})
    cfg.randomization_profile = profile
    cfg.privileged_critic = full
    cfg.randomization.nominal_fraction = 0.2 if full else 0.0
    if not full:
        for group in ("pose", "bias", "delay", "disturbance"):
            setattr(cfg.randomization, f"{group}_scale", 0.0)
        cfg.imu.enabled = not play
        for name, func in (("gravity", gravity_with_bias), ("angular_velocity", angular_velocity_with_bias)):
            cfg.observations["actor"].terms[name].func = func
    motor = cfg.scene.entities["robot"].articulation.actuators[0]
    if motor.delay_min_lag != motor.delay_max_lag:
        raise ValueError("Expected a fixed nominal motor delay before adding training DR")
    cfg.nominal_motor_delay_steps = motor.delay_min_lag
    from .privileged import PrivilegedHandState

    if full:
        cfg.observations["critic"].terms["domain_state"] = ObservationTermCfg(func=PrivilegedHandState)
    if play:
        cfg.randomization.mode = "off"
        return cfg

    # The controller, cutoff, slew limits and nominal 20 ms delay stay unchanged.
    # mjlab's existing command buffer samples a 10--30 ms training delay.
    if full:
        motor.delay_min_lag = 2
        motor.delay_max_lag = 6
        motor.delay_hold_prob = 1.0
        for name, func in (
            ("joint_pos", joint_pos_with_bias),
            ("gravity", gravity_with_bias),
            ("angular_velocity", angular_velocity_with_bias),
        ):
            cfg.observations["actor"].terms[name].func = func

    cfg.curriculum["randomization"] = CurriculumTermCfg(func=randomization_curriculum)
    for quantity in (
        "xy_error_m_s",
        "yaw_error_rad_s",
        "joint_speed_rms_rad_s",
        "speed_xy_m_s",
        "commanded_speed_m_s",
        "progress_m_s",
        "dr_level",
        "nominal_fraction",
    ):
        cfg.metrics[quantity] = MetricsTermCfg(func=locomotion_metric, params={"quantity": quantity})

    if full:
        cfg.events["reset"].func = reset_randomized_stance
        cfg.events["reset"].params.update(
            joint_noise=0.015,
            yaw_range=math.pi,
            position_range=((-0.02, 0.02), (-0.02, 0.02), (0.002, 0.006)),
            tilt_range=(-math.pi / 60, math.pi / 60),
        )
    # Model perturbations run before the stance reset; mjlab recomputes derived
    # inertial constants once after all reset events have fired.
    cfg.events = {
        "randomization_state": EventTermCfg(func=prepare_randomization, mode="reset"),
        "inertial_parameters": EventTermCfg(
            func=randomize_palm_inertia,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("right_palm_link",)),
                "alpha_range": (0.0, math.log(1.35) / 2),
                "t1_range": (-0.01, 0.01),
                "t2_range": (-0.015, 0.015),
                "t3_range": (-0.01, 0.01),
            },
        ),
        "contact_friction": EventTermCfg(
            func=randomize_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", geom_names=(".*_col", "right_palm_collision", "right_mount_collision")
                ),
                "ranges": (0.3, 1.3),
                "shared_random": True,
            },
        ),
        "motor_gains": EventTermCfg(
            func=randomize_gains,
            mode="reset",
            params={"kp_range": (0.78, 1.22), "kd_range": (0.78, 1.22)},
        ),
        "motor_effort": EventTermCfg(
            func=randomize_effort,
            mode="reset",
            params={"effort_limit_range": (0.8, 1.0) if full else (1.0, 1.5)},
        ),
        "motor_delay": EventTermCfg(func=randomize_motor_delay, mode="reset"),
        **cfg.events,
        "palm_disturbances": EventTermCfg(
            func=PalmDisturbances,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("right_palm_link",)),
                "push": WrenchPulseCfg(
                    force_range=((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0)),
                    torque_range=((-0.005, 0.005),) * 3,
                    duration_s=(0.06, 0.16),
                    cooldown_s=(2.0, 5.0),
                ),
                "load": WrenchPulseCfg(
                    force_range=((-0.15, 0.15), (-0.15, 0.15), (-0.5, 0.0)),
                    torque_range=((-0.01, 0.01),) * 3,
                    duration_s=(1.0, 3.0),
                    cooldown_s=(1.0, 4.0),
                ),
            },
        ),
    }
    if full:
        cfg.events["palm_inertia"] = cfg.events.pop("inertial_parameters")
        # Keep inertia ahead of reset, with one coherent per-episode DR sample.
        cfg.events = {
            "randomization_state": cfg.events.pop("randomization_state"),
            "palm_inertia": cfg.events.pop("palm_inertia"),
            **cfg.events,
        }
    else:
        cfg.events["inertial_parameters"] = EventTermCfg(
            func=randomize_payload_com,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("dorsal_payload",))},
        )
        cfg.events.pop("motor_delay")
        cfg.events.pop("palm_disturbances")
        cfg.events = {
            "randomization_state": cfg.events.pop("randomization_state"),
            "palm_inertia": EventTermCfg(
                func=randomize_palm_mass_com,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=("right_palm_link",)),
                    "mass_range": (0.95, 1.05),
                    "com_range": (-0.0025, 0.0025),
                },
            ),
            **cfg.events,
        }
    return cfg
