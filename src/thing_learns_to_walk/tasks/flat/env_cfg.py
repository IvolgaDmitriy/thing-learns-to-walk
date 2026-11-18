# SPDX-License-Identifier: MIT
"""Five-contact stance with the refine-v3 reward settings."""

from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg

from .refined_rewards import apply_refined_rewards


def flat_env_cfg(num_envs=4096, play=False, *, hand_side="right"):
    cfg = baseline_env_cfg(num_envs, play, hand_side=hand_side)
    cfg.policy_variant = "flat"
    apply_refined_rewards(cfg, stand_motion_weight=-0.3)
    return cfg
