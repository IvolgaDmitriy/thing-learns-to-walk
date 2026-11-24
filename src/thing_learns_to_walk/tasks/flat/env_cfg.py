# SPDX-License-Identifier: MIT
"""Baseline-derived experiments in quiet stopping and useful finger support."""

from dataclasses import dataclass, field, fields

from mjlab.managers import MetricsTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.sensor import ContactMatch

from thing_learns_to_walk.common.env_cfg import RandomizedHandEnvCfg
from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg

from .commands import FlatVelocityCommandCfg
from .contact import PadContactSensorCfg
from .control import PreloadedPositionActuatorCfg
from .critic import FlatCriticState
from .rewards import (
    GaitCfg,
    gait_metric,
    invalid_support,
    soft_joint_limits,
    stop_joint_speed,
    stop_target_increment,
    unloaded_fingers,
)


@dataclass(kw_only=True)
class FlatEnvCfg(RandomizedHandEnvCfg):
    gait: GaitCfg = field(default_factory=GaitCfg)


def flat_env_cfg(num_envs=4096, play=False):
    base = baseline_env_cfg(num_envs, play)
    cfg = FlatEnvCfg(**{item.name: getattr(base, item.name) for item in fields(base)})
    cfg.policy_variant = "flat"
    cfg.commands["twist"] = FlatVelocityCommandCfg(
        limits=base.commands["twist"].limits,
        max_linear_speed=base.commands["twist"].max_linear_speed,
        resampling_time_range=(6, 10),
        fixed_command=(0, 0, 0) if play else None,
        debug_vis=play,
    )
    motor = cfg.scene.entities["robot"].articulation.actuators[0]
    cfg.scene.entities["robot"].articulation.actuators = (
        PreloadedPositionActuatorCfg(**{item.name: getattr(motor, item.name) for item in fields(motor)}),
    )
    cfg.scene.sensors += (
        PadContactSensorCfg(
            name="pad_contact",
            primary=ContactMatch(mode="subtree", entity="robot", pattern="right_finger[1-5]_link4"),
            secondary=ContactMatch(mode="geom", pattern="table"),
            fields=("found", "force", "pos", "normal"),
            reduce="maxforce",
            num_slots=4,
        ),
    )
    cfg.privileged_critic = True
    cfg.observations["critic"].terms["domain_state"] = ObservationTermCfg(func=FlatCriticState)
    cfg.rewards["track_xy"].weight = 2.0
    cfg.rewards["track_yaw"].weight = 1.0
    for name, func, weight in (
        ("stop_joint_speed", stop_joint_speed, -0.10),
        ("stop_target_increment", stop_target_increment, -0.05),
        ("invalid_support", invalid_support, -0.10),
        ("unloaded_fingers", unloaded_fingers, -0.10),
        ("soft_joint_limits", soft_joint_limits, -0.02),
    ):
        cfg.rewards[name] = RewardTermCfg(func=func, weight=weight)
    for quantity in ("pad_load_fraction", "invalid_support", "max_unloaded_s", "stop_joint_speed", "soft_limit_cost"):
        cfg.metrics[quantity] = MetricsTermCfg(func=gait_metric, params={"quantity": quantity})
    return cfg
