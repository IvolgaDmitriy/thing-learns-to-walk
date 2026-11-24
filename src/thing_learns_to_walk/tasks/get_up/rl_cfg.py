"""PPO configuration for the recovery actor and asymmetric critic."""

from thing_learns_to_walk.tasks.baseline.rl_cfg import velocity_ppo_cfg


def get_up_ppo_cfg():
    cfg = velocity_ppo_cfg("getup")
    cfg.critic.hidden_dims = (1024, 1024, 512, 256)
    cfg.obs_groups = {"actor": ("actor",), "critic": ("critic", "actor")}
    return cfg
