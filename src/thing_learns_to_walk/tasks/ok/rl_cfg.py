# SPDX-License-Identifier: MIT
"""Native PPO settings for the OK gesture."""

from dataclasses import dataclass, fields
from typing import Literal

from thing_learns_to_walk.tasks.dance.rl_cfg import DancePpoRunnerCfg, dance_ppo_cfg


@dataclass
class OkPpoRunnerCfg(DancePpoRunnerCfg):
    initial_checkpoint_mode: Literal["resume", "finetune"] = "resume"
    """Resume all learning state, or transfer the actor to a fresh critic/optimizer."""


def ok_ppo_cfg():
    base = dance_ppo_cfg()
    cfg = OkPpoRunnerCfg(**{item.name: getattr(base, item.name) for item in fields(base)})
    cfg.experiment_name = "wuji_hand2_ok"
    cfg.actor.distribution_cfg["init_std"] = 0.3
    cfg.actor.distribution_cfg["std_range"] = (0.03, 0.5)
    cfg.algorithm.entropy_coef = 0.003
    cfg.max_iterations = 8000
    return cfg
