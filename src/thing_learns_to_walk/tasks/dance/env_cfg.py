# SPDX-License-Identifier: MIT
"""A fresh Baseline-derived hand scene with BeyondMimic-style tracking terms."""

import copy
from dataclasses import fields
from functools import partial

from mjlab.envs import mdp as base
from mjlab.managers import (
    CurriculumTermCfg,
    MetricsTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp as tracking
from mjlab.utils.noise import UniformNoiseCfg

from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg
from thing_learns_to_walk.tasks.baseline.mdp import palm_contact
from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec
from thing_learns_to_walk.tasks.get_up.contact import finger_contact_cost, finger_pair_sensors

from . import mdp
from .command import DanceMotionCommandCfg
from .control import DancePositionActionCfg, DancePositionActuatorCfg
from .motion import DEFAULT_MOTION_FILE

TRACKED_BODIES = ("right_palm_link", *(f"right_finger{f}_link{j}" for f in range(1, 6) for j in range(1, 5)))


def dance_env_cfg(num_envs=2048, play=False):
    # Start with a fresh baseline; select nominal physics before replacing its
    # command/MDP. Baseline's payload DR and velocity metrics do not apply here.
    cfg = baseline_env_cfg(num_envs, play=True)
    cfg.policy_variant = "dance"
    cfg.randomization.mode = "off"
    cfg.imu.enabled = False
    cfg.curriculum.clear()
    cfg.metrics.clear()
    cfg.events = {"reset": cfg.events["reset"]}
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(floating_hand_spec, stiffness_scale=1.0, payload_mass=0.0, friction=0.88)
    # The reference legitimately approaches hard joint limits; do not clip its
    # RSI poses to Baseline's 90% soft range. The original hard limits remain.
    robot.articulation.soft_joint_pos_limit_factor = 1.0
    motor = robot.articulation.actuators[0]
    robot.articulation.actuators = (
        DancePositionActuatorCfg(**{item.name: getattr(motor, item.name) for item in fields(motor)}),
    )
    action = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = DancePositionActionCfg(
        entity_name=action.entity_name,
        actuator_names=action.actuator_names,
        scale=action.scale,
        use_default_offset=action.use_default_offset,
    )
    cfg.commands = {
        "motion": DanceMotionCommandCfg(
            entity_name="robot",
            motion_file=DEFAULT_MOTION_FILE,
            anchor_body_name="right_palm_link",
            body_names=TRACKED_BODIES,
            resampling_time_range=(1e9, 1e9),
            debug_vis=play,
            sampling_mode="start" if play else "adaptive",
            pose_range={} if play else {"x": (-0.001, 0.001), "y": (-0.001, 0.001), "z": (0, 0.001)},
            velocity_range={} if play else {"x": (-0.01, 0.01), "y": (-0.01, 0.01)},
            joint_position_range=(0, 0) if play else (-0.005, 0.005),
            adaptive_kernel_size=3,
            adaptive_uniform_ratio=0.1,
            adaptive_alpha=0.001,
        )
    }
    actor = {
        "joint_pos": ObservationTermCfg(func=base.joint_pos_rel, noise=UniformNoiseCfg(n_min=-0.005, n_max=0.005)),
        "joint_vel": ObservationTermCfg(func=base.joint_vel_rel, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05)),
        "gravity": ObservationTermCfg(func=base.projected_gravity, noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01)),
        "angular_velocity": ObservationTermCfg(func=base.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02)),
        "last_action": ObservationTermCfg(func=base.last_action),
        "action_target": ObservationTermCfg(func=mdp.action_target),
        "motion": ObservationTermCfg(func=base.generated_commands, params={"command_name": "motion"}),
    }
    # Keep global pose information privileged. The actor's measured signals
    # require only joint encoders and palm-frame gravity/gyro, as in deployment.
    critic = copy.deepcopy(actor)
    for term in critic.values():
        term.noise = None
    critic.update(
        anchor_position=ObservationTermCfg(func=mdp.anchor_position),
        anchor_orientation=ObservationTermCfg(func=mdp.anchor_orientation),
        tip_positions=ObservationTermCfg(func=mdp.target_tips),
        body_positions=ObservationTermCfg(func=tracking.robot_body_pos_b, params={"command_name": "motion"}),
        body_orientations=ObservationTermCfg(func=tracking.robot_body_ori_b, params={"command_name": "motion"}),
        linear_velocity=ObservationTermCfg(func=base.base_lin_vel),
        filtered_target=ObservationTermCfg(func=mdp.drive_state),
        contact_loads=ObservationTermCfg(func=mdp.contact_loads),
        com_margin=ObservationTermCfg(func=mdp.com_observation),
    )
    actor.update(
        reference_gravity=ObservationTermCfg(func=mdp.reference_gravity),
        tip_position_error=ObservationTermCfg(
            func=mdp.local_tip_error, noise=UniformNoiseCfg(n_min=-0.0005, n_max=0.0005)
        ),
    )
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor, history_length=4, enable_corruption=not play),
        "critic": ObservationGroupCfg(terms=critic, enable_corruption=False),
    }
    cfg.scene.sensors += (
        ContactSensorCfg(
            name="dance_contact",
            primary=ContactMatch(
                mode="subtree", entity="robot", pattern=tuple(f"right_finger{f}_link4" for f in range(1, 6))
            ),
            secondary=ContactMatch(mode="geom", pattern="table"),
            fields=("found", "force", "pos"),
            reduce="maxforce",
            num_slots=1,
        ),
        *finger_pair_sensors(cfg.decimation),
    )
    regularization = {
        name: cfg.rewards[name] for name in ("action_rate", "torque", "joint_acceleration", "undesired_contact")
    }
    command = {"command_name": "motion"}
    cfg.rewards = {
        "anchor_position": RewardTermCfg(
            func=tracking.motion_global_anchor_position_error_exp, weight=2.0, params={**command, "std": 0.004}
        ),
        "anchor_orientation": RewardTermCfg(
            func=tracking.motion_global_anchor_orientation_error_exp, weight=2.0, params={**command, "std": 0.05}
        ),
        "body_position": RewardTermCfg(func=mdp.track_relative_bodies, weight=1.0, params={**command, "std": 0.012}),
        "body_orientation": RewardTermCfg(
            func=mdp.track_relative_bodies, weight=0.5, params={**command, "std": 0.35, "orientation": True}
        ),
        "body_linear_velocity": RewardTermCfg(
            func=tracking.motion_global_body_linear_velocity_error_exp, weight=0.2, params={**command, "std": 0.10}
        ),
        "body_angular_velocity": RewardTermCfg(
            func=tracking.motion_global_body_angular_velocity_error_exp, weight=0.2, params={**command, "std": 1.0}
        ),
        "joint_position": RewardTermCfg(func=mdp.track_joints, weight=2.0, params={"std": 0.25}),
        "joint_velocity": RewardTermCfg(func=mdp.track_joints, weight=0.3, params={"std": 1.5, "velocity": True}),
        "gesture_position": RewardTermCfg(
            func=mdp.track_joints, weight=3.0, params={"std": 0.06, "gestures_only": True}
        ),
        "gesture_velocity": RewardTermCfg(
            func=mdp.track_joints, weight=0.7, params={"std": 0.5, "velocity": True, "gestures_only": True}
        ),
        "quiet_gesture_bases": RewardTermCfg(func=mdp.quiet_gesture_bases, weight=-0.15),
        "palm_linear_velocity": RewardTermCfg(
            func=tracking.motion_global_body_linear_velocity_error_exp,
            weight=0.5,
            params={**command, "std": 0.015, "body_names": ("right_palm_link",)},
        ),
        "palm_angular_velocity": RewardTermCfg(
            func=tracking.motion_global_body_angular_velocity_error_exp,
            weight=0.5,
            params={**command, "std": 0.15, "body_names": ("right_palm_link",)},
        ),
        "fingertips": RewardTermCfg(func=mdp.track_tips, weight=1.0, params={"std": 0.004}),
        "local_fingertips": RewardTermCfg(func=mdp.track_local_tips, weight=2.0, params={"std": 0.004}),
        "support": RewardTermCfg(func=mdp.support_match, weight=1.0),
        "com_support": RewardTermCfg(func=mdp.com_support, weight=0.5, params={"margin": 0.005}),
        "support_slip": RewardTermCfg(func=mdp.support_slip, weight=-0.3, params={"speed_scale": 0.02}),
        "palm_contact": RewardTermCfg(func=palm_contact, weight=-2.0),
        "finger_contact": RewardTermCfg(func=finger_contact_cost, weight=-0.5),
        **regularization,
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=base.time_out, time_out=True),
        "tracking_lost": TerminationTermCfg(func=mdp.failed_tracking),
    }
    cfg.episode_length_s = 1e9 if play else 120.0
    if not play:
        # Start with a usable imitation signal before demanding millimetre
        # precision. These are control steps, independent of world count;
        # the runner restores this clock when resuming a checkpoint.
        for name, stages in (
            ("gesture_position", ((0, 0.20), (6_000, 0.12), (12_000, 0.09), (24_000, 0.06))),
            ("fingertips", ((0, 0.012), (6_000, 0.008), (12_000, 0.006), (24_000, 0.004))),
            ("local_fingertips", ((0, 0.012), (6_000, 0.008), (12_000, 0.006), (24_000, 0.004))),
        ):
            cfg.curriculum[name + "_precision"] = CurriculumTermCfg(
                func=base.reward_curriculum,
                params={
                    "reward_name": name,
                    "stages": [{"step": step, "params": {"std": std}} for step, std in stages],
                },
            )
    cfg.metrics = {
        name: MetricsTermCfg(func=mdp.tracking_metric, params={"quantity": name})
        for name in ("joint_rmse_rad", "tip_rmse_m", "com_margin_m", "tripod_loaded", "phase")
    }
    return cfg
