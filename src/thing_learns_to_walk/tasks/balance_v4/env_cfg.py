# SPDX-License-Identifier: MIT
"""Recurrent control on a size 7 ball with independent per-world curricula."""

from mjlab.managers import CurriculumTermCfg, EventTermCfg, MetricsTermCfg, ObservationTermCfg, RewardTermCfg

from ..balance_v2.env_cfg import balance_v2_env_cfg, balance_v2_ppo_cfg
from . import physics, randomization, rewards
from .curriculum import PracticeCommandCfg, assistance, curriculum, rolling_distance


def balance_v4_env_cfg(num_envs=2048, play=False):
    cfg = balance_v2_env_cfg(num_envs, play)
    cfg.policy_variant = "balance_v4"
    cfg.observations["actor"].history_length = 1
    cfg.observations["critic"].terms["assistance"] = ObservationTermCfg(func=assistance)
    cfg.commands["twist"] = PracticeCommandCfg(
        stand_fraction=0.15,
        resampling_time_range=(4.0, 7.0),
        fixed_command=(0, 0, 0) if play else None,
        debug_vis=play,
    )
    if not play:
        cfg.episode_length_s = 10.0
        # Sample the full envelope, then select per-world ranges before applying DR.
        cfg.randomization.warmup_steps = cfg.randomization.ramp_steps = 0
        cfg.curriculum = {"balance": CurriculumTermCfg(func=curriculum)}
        cfg.events["randomization_state"].func = randomization.sample
        cfg.events["palm_inertia"].func = randomization.inertia
        cfg.events["contact_friction"].func = randomization.contacts
        cfg.events["motor_gains"].func = randomization.motors
        cfg.events["motor_gains"].params.update(cfg.events.pop("motor_effort").params)
        cfg.events["stabilize"] = EventTermCfg(func=physics.stabilize, mode="step")
        cfg.events["push"] = EventTermCfg(func=physics.push, mode="interval", interval_range_s=(2.0, 4.0))

    cfg.metrics["rolling_distance_m"] = MetricsTermCfg(func=rolling_distance, reduce="sum")
    tips = cfg.rewards.pop("footprint").params["asset_cfg"]
    for key in ("finger_transfer", "track_velocity", "tip_support"):
        cfg.rewards.pop(key)
    cfg.rewards.update(
        posture=RewardTermCfg(func=rewards.posture, weight=0.8),
        tip_clearance=RewardTermCfg(func=rewards.tip_clearance, weight=0.4, params={"asset_cfg": tips}),
        track_ball=RewardTermCfg(func=rewards.track, weight=3.0, params={"body": "ball"}),
        track_palm=RewardTermCfg(func=rewards.track, weight=2.0, params={"body": "palm"}),
        rolling_progress=RewardTermCfg(func=rewards.RollingProgress, weight=4.0),
    )
    return cfg


def balance_v4_ppo_cfg():
    cfg = balance_v2_ppo_cfg()
    cfg.experiment_name = "wuji_hand2_velocity_balance_v4"
    cfg.actor.class_name = "RNNModel"
    cfg.actor.rnn_type = "lstm"
    cfg.actor.rnn_hidden_dim = 256
    cfg.actor.rnn_num_layers = 1
    return cfg
