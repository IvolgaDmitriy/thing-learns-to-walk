# SPDX-License-Identifier: MIT
"""Baseline-derived experiments in quiet stopping and useful finger support."""

from dataclasses import dataclass, field, fields

from mjlab.managers import ObservationTermCfg

from thing_learns_to_walk.common.env_cfg import RandomizedHandEnvCfg
from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg
from thing_learns_to_walk.tasks.drive import set_uniform_pd_gains

from .commands import FlatVelocityCommandCfg
from .contact import pad_contact_cfg
from .control import PreloadedPositionActuatorCfg
from .critic import FlatCriticState
from .rewards import GaitCfg, gait_metrics, gait_rewards


@dataclass(kw_only=True)
class FlatEnvCfg(RandomizedHandEnvCfg):
    gait: GaitCfg = field(default_factory=GaitCfg)


def flat_env_cfg(num_envs=2048, play=False):
    base = baseline_env_cfg(num_envs, play)
    cfg = FlatEnvCfg(**{item.name: getattr(base, item.name) for item in fields(base)})
    cfg.policy_variant = "flat"
    set_uniform_pd_gains(cfg, kp=1.0, kd=0.02, preserve_stance_preload=True)
    command = base.commands["twist"]
    cfg.commands["twist"] = FlatVelocityCommandCfg(
        limits=command.limits,
        max_linear_speed=command.max_linear_speed,
        resampling_time_range=command.resampling_time_range,
        fixed_command=command.fixed_command,
        debug_vis=command.debug_vis,
    )
    motor = cfg.scene.entities["robot"].articulation.actuators[0]
    cfg.scene.entities["robot"].articulation.actuators = (
        PreloadedPositionActuatorCfg(**{item.name: getattr(motor, item.name) for item in fields(motor)}),
    )
    cfg.scene.sensors += (pad_contact_cfg(),)
    cfg.privileged_critic = True
    cfg.observations["critic"].terms["domain_state"] = ObservationTermCfg(func=FlatCriticState)
    cfg.rewards["track_xy"].weight = 2.0
    cfg.rewards["track_yaw"].weight = 1.0
    cfg.rewards["footprint"].weight = -60.0
    cfg.rewards["joint_acceleration"].weight = -5e-7
    cfg.rewards.update(gait_rewards())
    cfg.metrics.update(gait_metrics())
    return cfg
