# SPDX-License-Identifier: MIT
"""A fresh Baseline scene for a one-shot flange rise and terminal gesture."""

import copy
from dataclasses import fields
from functools import partial

from mjlab.envs import mdp as base
from mjlab.managers import MetricsTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.noise import UniformNoiseCfg

from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg
from thing_learns_to_walk.tasks.dance import mdp as tracking
from thing_learns_to_walk.tasks.dance.control import DancePositionActuatorCfg
from thing_learns_to_walk.tasks.dance.env_cfg import TRACKED_BODIES
from thing_learns_to_walk.tasks.get_up.contact import finger_pair_sensors

from . import mdp
from .command import OkMotionCommandCfg
from .control import OkPositionActionCfg, middle_guard_state
from .motion import DEFAULT_MOTION_FILE
from .randomization import configure_randomization
from .robot import scaled_hand_spec


def ok_env_cfg(num_envs=2048, play=False):
    cfg = baseline_env_cfg(num_envs, play=True)
    cfg.policy_variant = "ok"
    cfg.imu.enabled = False
    cfg.curriculum.clear()
    cfg.metrics.clear()
    cfg.events = {"reset": cfg.events["reset"]}
    robot = cfg.scene.entities["robot"]
    # The WujiHand 2 used for hardware experiments weighed 868 g on its own.
    # This is the nominal mass before domain randomization.
    robot.spec_fn = partial(scaled_hand_spec, stiffness_scale=1.0, payload_mass=0.0, friction=0.88, total_mass_kg=0.868)
    robot.articulation.soft_joint_pos_limit_factor = 1.0
    motor = robot.articulation.actuators[0]
    robot.articulation.actuators = (
        DancePositionActuatorCfg(**{f.name: getattr(motor, f.name) for f in fields(motor)}),
    )
    action = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = OkPositionActionCfg(
        entity_name=action.entity_name,
        actuator_names=action.actuator_names,
        scale=action.scale,
        use_default_offset=action.use_default_offset,
    )
    cfg.commands = {
        "motion": OkMotionCommandCfg(
            entity_name="robot",
            motion_file=DEFAULT_MOTION_FILE,
            anchor_body_name="right_palm_link",
            body_names=TRACKED_BODIES,
            resampling_time_range=(1e9, 1e9),
            debug_vis=play,
            sampling_mode="start" if play else "adaptive",
            reset_mode="start" if play else "mixed",
            pose_range={} if play else {"z": (0, 0.0005)},
            velocity_range={},
            joint_position_range=(0, 0) if play else (-0.003, 0.003),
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
        "action_target": ObservationTermCfg(func=tracking.action_target),
        "motion": ObservationTermCfg(func=base.generated_commands, params={"command_name": "motion"}),
        "reference_gravity": ObservationTermCfg(func=tracking.reference_gravity),
        "tip_position_error": ObservationTermCfg(func=tracking.local_tip_error),
    }
    critic = copy.deepcopy(actor)
    for term in critic.values():
        term.noise = None
    critic.update(
        anchor_position=ObservationTermCfg(func=tracking.anchor_position),
        anchor_orientation=ObservationTermCfg(func=tracking.anchor_orientation),
        linear_velocity=ObservationTermCfg(func=base.base_lin_vel),
        drive_state=ObservationTermCfg(func=tracking.drive_state),
        contact_loads=ObservationTermCfg(func=mdp.contact_loads),
        middle_guard=ObservationTermCfg(func=middle_guard_state),
    )
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor, history_length=4, enable_corruption=not play),
        "critic": ObservationGroupCfg(terms=critic, enable_corruption=False),
    }
    for name, mode, pattern in (
        ("flange_fingers", "subtree", tuple(f"right_finger{f}_link1" for f in range(1, 6))),
        ("flange_palm", "geom", "right_palm_collision"),
        ("flange_mount", "geom", "right_mount_collision"),
    ):
        cfg.scene.sensors += (
            ContactSensorCfg(
                name=name,
                primary=ContactMatch(mode=mode, entity="robot", pattern=pattern),
                secondary=ContactMatch(mode="geom", pattern="table"),
                fields=("found", "force"),
                reduce="netforce",
            ),
        )
    cfg.scene.sensors += finger_pair_sensors(cfg.decimation)
    regularization = {name: cfg.rewards[name] for name in ("action_rate", "torque", "joint_acceleration")}
    cfg.rewards = {
        "orientation": RewardTermCfg(func=mdp.orientation_reward, weight=3.0),
        "posture": RewardTermCfg(func=mdp.posture_reward, weight=4.0),
        "local_fingertips": RewardTermCfg(func=mdp.fingertip_reward, weight=3.0),
        "joint_tracking_cost": RewardTermCfg(func=mdp.joint_tracking_cost, weight=-1.0),
        "fingertip_tracking_cost": RewardTermCfg(func=mdp.fingertip_tracking_cost, weight=-1.0),
        "joint_velocity": RewardTermCfg(func=tracking.track_joints, weight=0.3, params={"std": 1.5, "velocity": True}),
        "rise_plane": RewardTermCfg(func=mdp.rise_plane_cost, weight=-3.0),
        "sideways_rotation": RewardTermCfg(func=mdp.sideways_rotation_cost, weight=-0.02),
        "flange_support": RewardTermCfg(func=mdp.flange_support, weight=3.0),
        "terminal_gesture": RewardTermCfg(func=mdp.terminal_gesture, weight=5.0),
        "quiet_hold": RewardTermCfg(func=mdp.quiet_hold, weight=0.5),
        "terminal_contact": RewardTermCfg(func=mdp.terminal_contact_cost, weight=-1.0),
        "finger_contact": RewardTermCfg(func=mdp.unintended_finger_contact_cost, weight=-0.5),
        **regularization,
    }
    cfg.terminations = {"escaped": TerminationTermCfg(func=mdp.escaped)}
    if not play:
        cfg.terminations["time_out"] = TerminationTermCfg(func=base.time_out, time_out=True)
    cfg.episode_length_s = 1e9 if play else 14.0
    cfg.metrics = {
        "held_gesture": MetricsTermCfg(func=mdp.HeldGesture, reduce="last"),
        "standing": MetricsTermCfg(func=mdp.standing),
        "flange_support": MetricsTermCfg(func=mdp.flange_support),
        **{
            name: MetricsTermCfg(func=mdp.tracking_metric, params={"quantity": name})
            for name in ("joint_rmse_rad", "local_tip_rmse_m", "side_tilt_deg")
        },
    }
    return configure_randomization(cfg, play)
