# SPDX-License-Identifier: MIT
"""PPO settings using the project's runner and mjlab's regular learning loop."""

from dataclasses import dataclass, fields

from thing_learns_to_walk.tasks.baseline.rl_cfg import HandPpoRunnerCfg, velocity_ppo_cfg


@dataclass
class DancePpoRunnerCfg(HandPpoRunnerCfg):
    freeze_actor_normalizer: bool = False
    """Keep learned input statistics fixed during explicit checkpoint refinement."""


def dance_ppo_cfg():
    base = velocity_ppo_cfg("dance")
    cfg = DancePpoRunnerCfg(**{item.name: getattr(base, item.name) for item in fields(base)})
    cfg.experiment_name = "wuji_hand2_dance_tracking"
    cfg.actor.distribution_cfg["init_std"] = 0.1
    cfg.actor.distribution_cfg["std_range"] = (0.03, 0.1)
    cfg.algorithm.class_name = "thing_learns_to_walk.common.ppo:DiagnosticPPO"
    cfg.algorithm.entropy_coef = 0.0005
    cfg.obs_groups = {"actor": ("actor",), "critic": ("critic", "actor")}
    cfg.critic.hidden_dims = (1024, 512, 256)
    cfg.max_iterations = 20_000
    cfg.save_interval = 250
    return cfg
