# SPDX-License-Identifier: MIT
"""The three supported velocity presets; selected upstream behavior is preserved."""

import copy
import math
from dataclasses import fields
from functools import partial

import torch
from mjlab.envs import mdp as base
from mjlab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.noise import UniformNoiseCfg

from . import mdp
from .locomotion import (
    FIVE_CONTACT_Q,
    STIFFNESS_SCALE,
    FilteredPositionActuatorCfg,
    IncrementalPositionActionCfg,
    LiftReward,
    NormalizedEffortCost,
    WarmupVelocityCommandCfg,
    acceleration_cost,
    action_rate,
    angular_xy_cost,
    direction_cost,
    fallen,
    footprint_cost,
    frame_quat,
    non_tip_contact,
    privileged_state,
    reset_stance,
    settled_reference,
    stand_motion_cost,
    torque_cost,
    tracking,
    vertical_cost,
)
from .robot import JOINT_NAMES, floating_hand_spec
from .scene import base_env_cfg
from .step_contact import StepContactSensorCfg
from .thumb import ThumbClearanceLiftReward, ThumbCycleUnloadingCost, ThumbStepCycleCost

RAISED_Q = (
    0.80501844,
    -0.85548642,
    0.01292558,
    0.53381583,
    0.44951084,
    -0.1472796,
    1.03350963,
    0.5850387,
    0.44092644,
    -0.03655405,
    0.99420427,
    0.5539424,
    0.46917227,
    0.25904681,
    0.92536121,
    0.47928155,
    0.89716867,
    0.48495982,
    0.10839126,
    0.4906623,
)
RAISED_ROOT = (
    0.01171487,
    0.00680455,
    0.12,
    0.61237244,
    -0.35355339,
    -0.35355339,
    0.61237244,
)


def _velocity_env_cfg(num_envs=4096, play=False, joint_targets=None, initial_root=None):
    cfg = base_env_cfg(num_envs, play)
    q0 = FIVE_CONTACT_Q if joint_targets is None else joint_targets
    reference = settled_reference(joint_targets=q0, initial_root=initial_root)
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(floating_hand_spec, stiffness_scale=STIFFNESS_SCALE)
    robot.init_state.pos = tuple(reference["root"][:3])
    robot.init_state.rot = tuple(reference["root"][3:])
    robot.init_state.joint_pos = dict(zip(JOINT_NAMES, q0, strict=True))
    robot.articulation.actuators = (
        FilteredPositionActuatorCfg(target_names_expr=(".*",), delay_min_lag=4, delay_max_lag=4),
    )
    cfg.actions["joint_pos"] = IncrementalPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=0.06, use_default_offset=True
    )
    terms = {
        "joint_pos": ObservationTermCfg(func=base.joint_pos_rel, noise=UniformNoiseCfg(n_min=-0.005, n_max=0.005)),
        "gravity": ObservationTermCfg(func=base.projected_gravity, noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01)),
        "angular_velocity": ObservationTermCfg(func=base.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02)),
        "last_action": ObservationTermCfg(func=base.last_action),
        "command": ObservationTermCfg(func=base.generated_commands, params={"command_name": "twist"}),
    }
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=terms, history_length=8, enable_corruption=not play),
        "critic": ObservationGroupCfg(
            terms={
                **copy.deepcopy(terms),
                "state": ObservationTermCfg(func=privileged_state),
            },
            enable_corruption=False,
        ),
    }
    cfg.commands["twist"].limits = (0.05, 0.05, 0.45)
    cfg.commands["twist"].max_linear_speed = 0.05
    cfg.commands["twist"].resampling_time_range = (6, 10)
    cfg.commands["twist"] = WarmupVelocityCommandCfg(
        limits=(0.05, 0.05, 0.45),
        max_linear_speed=0.05,
        resampling_time_range=(6, 10),
        fixed_command=(0, 0, 0) if play else None,
        debug_vis=play,
    )
    cfg.events["reset"].func = reset_stance
    cfg.events["reset"].params["reference"] = reference
    cfg.scene.sensors += (
        ContactSensorCfg(
            name="non_tip_contact",
            primary=ContactMatch(mode="geom", entity="robot", pattern="right_finger[1-5]_link[1-3]_col"),
            secondary=ContactMatch(mode="geom", pattern="table"),
            fields=("found",),
        ),
    )
    kinematics = {
        "asset_cfg": SceneEntityCfg("robot", site_names=("right_finger[1-5]_tip",)),
        "offset": reference["frame_offset"],
    }
    cfg.rewards = {
        "track_xy": RewardTermCfg(func=tracking, weight=1, params={"linear_width": 0.03}),
        "track_yaw": RewardTermCfg(func=tracking, weight=0.5, params={"angular": True}),
        "footprint": RewardTermCfg(
            func=footprint_cost,
            weight=-30,
            params={**kinematics, "reference": reference["footprint"]},
        ),
        "lift": RewardTermCfg(func=LiftReward, weight=6.25, params=dict(kinematics)),
        "direction": RewardTermCfg(func=direction_cost, weight=-0.5, params=dict(kinematics)),
        "undesired_contact": RewardTermCfg(func=non_tip_contact, weight=-1),
        "vertical": RewardTermCfg(func=vertical_cost, weight=-2),
        "angular_xy": RewardTermCfg(func=angular_xy_cost, weight=-0.05),
        "action_rate": RewardTermCfg(func=action_rate, weight=-0.01),
        "torque": RewardTermCfg(func=torque_cost, weight=-2.5e-5),
        "joint_acceleration": RewardTermCfg(func=acceleration_cost, weight=-2.5e-7),
    }
    cfg.terminations["fallen"] = TerminationTermCfg(func=fallen)
    # Match the paper's 200 Hz physics / 50 Hz policy. A 12 s CPU comparison
    # against 500 Hz gave 0.001 rad joint RMS and 0.1 mm root-height RMS error.
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4
    return cfg


def flat_env_cfg(num_envs=4096, play=False):
    """Freeze the effective settings of refine-v3, including its CLI overrides."""
    cfg = _velocity_env_cfg(num_envs, play)
    for key in ("track_xy", "track_yaw"):
        cfg.rewards[key].params["kernel"] = "pseudo_huber"
    cfg.rewards["track_yaw"].params["angular_width"] = 0.15
    cfg.rewards["lift"].params["hold_steps"] = 24000  # Iteration 1000 * 24, not 5000.
    cfg.rewards["stand_motion"] = RewardTermCfg(func=stand_motion_cost, weight=-0.3)
    cfg.rewards["normalized_effort"] = RewardTermCfg(func=NormalizedEffortCost, weight=-0.02)
    return cfg


def thumb_env_cfg(num_envs=4096, play=False):
    cfg = flat_env_cfg(num_envs, play)
    cfg.policy_variant = "thumb"
    cfg.rewards["stand_motion"].weight = -1.2
    cfg.scene.sensors = tuple(
        StepContactSensorCfg(**{f.name: getattr(sensor, f.name) for f in fields(sensor)})
        if sensor.name == "finger_contact"
        else sensor
        for sensor in cfg.scene.sensors
    )
    cfg.rewards["thumb_lift"] = RewardTermCfg(
        func=ThumbClearanceLiftReward,
        weight=25.0,
        params={**copy.deepcopy(cfg.rewards["lift"].params), "clearance_m": 0.006, "air_s": 0.06},
    )
    cfg.rewards["thumb_step_clock"] = RewardTermCfg(
        func=ThumbStepCycleCost,
        weight=-0.15,
        params={"grace_cycles": 1.5},
    )
    cfg.rewards["thumb_unloading"] = RewardTermCfg(
        func=ThumbCycleUnloadingCost,
        weight=-3.0,
        params={"grace_cycles": 1.5},
    )
    return cfg


def stance_relative_fall(env, offset, nominal_height):
    gravity = torch.zeros(env.num_envs, 3, device=env.device)
    gravity[:, 2] = -1
    local = quat_apply_inverse(frame_quat(env, offset), gravity)
    roll = torch.atan2(-local[:, 1], -local[:, 2])
    pitch = torch.asin(local[:, 0].clamp(-1, 1))
    height = mdp.height(env)
    return (
        (roll.abs() > math.radians(35))
        | (pitch.abs() > math.radians(30))
        | (height < nominal_height - 0.04)
        | (height > nominal_height + 0.05)
        | (mdp.palm_contact(env) > 0)
    )


def raised_env_cfg(num_envs=4096, play=False):
    cfg = _velocity_env_cfg(num_envs, play, joint_targets=RAISED_Q, initial_root=RAISED_ROOT)
    reference = cfg.events["reset"].params["reference"]
    # A deliberately tilted nominal pose needs stance-relative attitude limits.
    cfg.terminations["fallen"] = TerminationTermCfg(
        func=stance_relative_fall,
        params={
            "offset": reference["frame_offset"],
            "nominal_height": reference["root"][2],
        },
    )
    cfg.policy_variant = "raised"
    return cfg
