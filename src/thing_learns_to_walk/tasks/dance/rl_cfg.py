# SPDX-License-Identifier: MIT
"""PPO settings using the project's runner and mjlab's regular learning loop."""

from thing_learns_to_walk.tasks.baseline.rl_cfg import velocity_ppo_cfg


def dance_ppo_cfg():
    cfg = velocity_ppo_cfg("dance")
    cfg.experiment_name = "wuji_hand2_dance_tracking"
    cfg.actor.distribution_cfg["init_std"] = 0.3
    cfg.obs_groups = {"actor": ("actor",), "critic": ("critic", "actor")}
    cfg.critic.hidden_dims = (1024, 512, 256)
    cfg.max_iterations = 20_000
    cfg.save_interval = 250
    return cfg
