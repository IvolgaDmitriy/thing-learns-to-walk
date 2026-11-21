# SPDX-License-Identifier: MIT
"""Build an independent five-contact baseline for each task."""

import copy
from functools import partial

from mjlab.envs import mdp as base
from mjlab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from thing_learns_to_walk.common.randomization import apply_domain_randomization

from .locomotion import (
    FIVE_CONTACT_Q,
    STIFFNESS_SCALE,
    FilteredPositionActuatorCfg,
    IncrementalPositionActionCfg,
    LiftReward,
    PaperVelocityCommandCfg,
    acceleration_cost,
    action_rate,
    angular_xy_cost,
    direction_cost,
    fallen,
    footprint_cost,
    non_tip_contact,
    privileged_state,
    reset_stance,
    settled_reference,
    torque_cost,
    tracking,
    vertical_cost,
)
from .robot import JOINT_NAMES, PAPER_PAYLOAD_MASS, floating_hand_spec
from .scene import base_env_cfg


def baseline_env_cfg(
    num_envs=4096,
    play=False,
    *,
    joint_targets=FIVE_CONTACT_Q,
    initial_root=None,
    randomization_profile="paper",
):
    cfg = base_env_cfg(num_envs, play)
    reference = copy.deepcopy(settled_reference(joint_targets=joint_targets, initial_root=initial_root))
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(
        floating_hand_spec,
        stiffness_scale=STIFFNESS_SCALE,
        payload_mass=PAPER_PAYLOAD_MASS,
        friction=0.88,
    )
    cfg.stance_frame_offset = tuple(reference["frame_offset"])
    robot.init_state.pos = tuple(reference["root"][:3])
    robot.init_state.rot = tuple(reference["root"][3:])
    robot.init_state.joint_pos = dict(zip(JOINT_NAMES, joint_targets, strict=True))
    robot.articulation.actuators = (
        FilteredPositionActuatorCfg(target_names_expr=(".*",), delay_min_lag=4, delay_max_lag=4),
    )
    cfg.actions["joint_pos"] = IncrementalPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=0.06, use_default_offset=True
    )
    terms = {
        "joint_pos": ObservationTermCfg(func=base.joint_pos_rel),
        "gravity": ObservationTermCfg(func=base.projected_gravity),
        "angular_velocity": ObservationTermCfg(func=base.base_ang_vel),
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
    cfg.commands["twist"] = PaperVelocityCommandCfg(
        limits=(0.16, 0.16, 0.45),
        max_linear_speed=2**0.5 * 0.16,
        stand_fraction=0.0,
        resampling_time_range=(6, 10),
        fixed_command=(0, 0, 0) if play else None,
        debug_vis=play,
    )
    cfg.events["reset"].func = reset_stance
    cfg.events["reset"].params["reference"] = reference
    cfg.events["reset"].params.update(joint_noise=0.0, yaw_range=0.0)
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
        "track_xy": RewardTermCfg(func=tracking, weight=1, params={"linear_width": 0.10}),
        "track_yaw": RewardTermCfg(func=tracking, weight=0.5, params={"angular": True, "angular_width": 0.225}),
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
    return apply_domain_randomization(cfg, play, profile=randomization_profile)
