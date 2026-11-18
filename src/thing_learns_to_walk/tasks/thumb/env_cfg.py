# SPDX-License-Identifier: MIT
"""Thumb V6 rewards and physics-rate contact sensing."""

import copy
from dataclasses import fields

from mjlab.managers import RewardTermCfg

from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg

from .refined_rewards import apply_refined_rewards
from .rewards import ThumbClearanceLiftReward, ThumbCycleUnloadingCost, ThumbStepCycleCost
from .step_contact import StepContactSensorCfg


def thumb_env_cfg(num_envs=4096, play=False, *, hand_side="right"):
    cfg = baseline_env_cfg(num_envs, play, hand_side=hand_side)
    cfg.policy_variant = "thumb"
    apply_refined_rewards(cfg, stand_motion_weight=-1.2)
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
