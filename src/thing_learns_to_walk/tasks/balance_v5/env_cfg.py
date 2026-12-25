# SPDX-License-Identifier: MIT
"""Bidirectional rolling practice on the free basketball."""

from dataclasses import asdict

from mjlab.managers import RewardTermCfg

from ..balance_v3.rewards import StaticSupport
from ..balance_v4.env_cfg import balance_v4_env_cfg, balance_v4_ppo_cfg
from . import rewards
from .curriculum import BidirectionalCommandCfg, curriculum


def balance_v5_env_cfg(num_envs=2048, play=False):
    cfg = balance_v4_env_cfg(num_envs, play)
    cfg.policy_variant = "balance_v5"
    cfg.commands["twist"] = BidirectionalCommandCfg(**asdict(cfg.commands["twist"]))
    if not play:
        cfg.curriculum["balance"].func = curriculum
    tips = cfg.rewards["tip_clearance"].params["asset_cfg"]
    cfg.rewards.update(
        heading_drift=RewardTermCfg(func=rewards.heading_drift, weight=-1.5),
        finger_cycles=RewardTermCfg(
            func=rewards.ForwardReturns,
            weight=2.0,
            params={"asset_cfg": tips, "offset": cfg.stance_frame_offset},
        ),
        static_support=RewardTermCfg(func=StaticSupport, weight=-0.75),
    )
    return cfg


def balance_v5_ppo_cfg():
    cfg = balance_v4_ppo_cfg()
    cfg.experiment_name = "wuji_hand2_velocity_balance_v5"
    return cfg
