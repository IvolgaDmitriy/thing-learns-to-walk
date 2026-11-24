"""PPO runner defaults for Flat locomotion."""

from thing_learns_to_walk.common.runner_cfg import robustness_ppo_cfg


def flat_ppo_cfg():
    cfg = robustness_ppo_cfg("flat")
    cfg.save_interval = 250
    return cfg
