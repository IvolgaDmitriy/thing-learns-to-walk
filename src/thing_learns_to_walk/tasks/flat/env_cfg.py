# SPDX-License-Identifier: MIT
"""Five-contact stance with the refine-v3 reward settings."""

from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg
from thing_learns_to_walk.tasks.baseline.locomotion import WarmupVelocityCommandCfg

from .refined_rewards import apply_refined_rewards


def flat_env_cfg(num_envs=4096, play=False):
    cfg = baseline_env_cfg(num_envs, play, randomization_profile="full")
    cfg.policy_variant = "flat"
    cfg.commands["twist"] = WarmupVelocityCommandCfg(
        limits=(0.25, 0.25, 0.45),
        max_linear_speed=0.25,
        resampling_time_range=(6, 10),
        fixed_command=(0, 0, 0) if play else None,
        debug_vis=play,
    )
    apply_refined_rewards(cfg, stand_motion_weight=-0.3)
    cfg.rewards["lift"].params["include_turns"] = True
    cfg.rewards["direction"].params["dead_speed"] = 0.002
    return cfg
