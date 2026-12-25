# SPDX-License-Identifier: MIT
"""Learn to roll with fingertip transfers before varying the full hand dynamics."""

from mjlab.managers import MetricsTermCfg, RewardTermCfg

from ..balance.env_cfg import balance_ppo_cfg, build_balance_env
from ..ok.randomization import POLICY_STEPS_PER_ITERATION, configure_randomization
from . import rewards
from .stance import configure_hand


def balance_v2_env_cfg(num_envs=2048, play=False):
    cfg = build_balance_env(num_envs, play, configure_hand)
    cfg.policy_variant = "balance_v2"
    command = cfg.commands["twist"]
    command.min_moving_speed = 0.02
    command.roll_ramp_steps = 2000 * POLICY_STEPS_PER_ITERATION
    command.yaw_start_steps = 2000 * POLICY_STEPS_PER_ITERATION
    command.yaw_ramp_steps = 1000 * POLICY_STEPS_PER_ITERATION

    # Keep the walking IMU model and the free ball. Replace the paper's
    # palm and payload events with OK's whole-hand sample, once per reset.
    cfg.events = {name: cfg.events[name] for name in ("basketball", "reset") if name in cfg.events}
    configure_randomization(cfg, play)
    cfg.randomization_profile = "ok"

    footprint = cfg.rewards["footprint"]
    footprint.func = rewards.footprint
    cfg.rewards["track_velocity"].func = rewards.track_velocity
    cfg.rewards["rolling_progress"] = RewardTermCfg(func=rewards.RollingProgress, weight=3.0)
    cfg.rewards["finger_transfer"] = RewardTermCfg(
        func=rewards.FingerTransfer,
        weight=8.0,
        params={key: footprint.params[key] for key in ("asset_cfg", "offset")},
    )
    cfg.metrics["ball_progress_m_s"] = MetricsTermCfg(func=rewards.ball_progress)
    return cfg


def balance_v2_ppo_cfg():
    cfg = balance_ppo_cfg()
    cfg.experiment_name = "wuji_hand2_velocity_balance_v2"
    cfg.max_iterations = 8000
    return cfg
