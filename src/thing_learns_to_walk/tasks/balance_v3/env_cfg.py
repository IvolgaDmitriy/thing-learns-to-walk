# SPDX-License-Identifier: MIT
"""Balance v3 retains the measured hand, controller and full OK randomization."""

from mjlab.managers import EventTermCfg, MetricsTermCfg, RewardTermCfg

from ..balance_v2.env_cfg import balance_v2_env_cfg, balance_v2_ppo_cfg
from . import rewards
from .practice import SteppingCommandCfg, lateral_spring


def balance_v3_env_cfg(num_envs=2048, play=False):
    cfg = balance_v2_env_cfg(num_envs, play)
    cfg.policy_variant = "balance_v3"
    cfg.commands["twist"] = SteppingCommandCfg(
        stand_fraction=0.15,
        resampling_time_range=(4.0, 7.0),
        fixed_command=(0, 0, 0) if play else None,
        debug_vis=play,
    )
    if not play:
        cfg.events["lateral_spring"] = EventTermCfg(
            func=lateral_spring, mode="step", params={"stiffness": 35.0, "damping": 4.0, "max_force": 0.75}
        )
    kinematics = cfg.rewards.pop("finger_transfer").params
    cfg.rewards["rolling_progress"].func = rewards.SupportedProgress
    cfg.rewards["finger_cycles"] = RewardTermCfg(func=rewards.FingerCycles, weight=3.0, params=dict(kinematics))
    cfg.rewards["loaded_stroke"] = RewardTermCfg(func=rewards.loaded_stroke, weight=1.5, params=dict(kinematics))
    cfg.rewards["static_support"] = RewardTermCfg(func=rewards.StaticSupport, weight=-1.2)
    for name in ("recent_count", "alternating"):
        cfg.metrics[name] = MetricsTermCfg(func=rewards.cycle_metric, params={"quantity": name})
    return cfg


def balance_v3_ppo_cfg():
    cfg = balance_v2_ppo_cfg()
    cfg.experiment_name = "wuji_hand2_velocity_balance_v3"
    return cfg
