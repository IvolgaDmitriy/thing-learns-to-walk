# SPDX-License-Identifier: MIT
"""Scratch-training defaults and explicit checkpoint options for the mjlab runner."""

from dataclasses import dataclass, fields
from typing import Literal

from thing_learns_to_walk.tasks.baseline.rl_cfg import HandPpoRunnerCfg, velocity_ppo_cfg


@dataclass
class RobustnessRunnerCfg(HandPpoRunnerCfg):
    initial_checkpoint_mode: Literal["resume", "finetune"] = "resume"
    """Finetune loads the actor with a new critic/optimizer; the global DR clock is retained."""
    freeze_actor_normalizer: bool = False
    """Keep imported actor input statistics fixed while updating actor weights."""


def robustness_ppo_cfg(variant):
    base = velocity_ppo_cfg(variant)
    cfg = RobustnessRunnerCfg(**{item.name: getattr(base, item.name) for item in fields(base)})
    cfg.critic.hidden_dims = (1024, 1024, 512, 256)
    # Native RSL-RL concatenation gives the value function the exact actor history
    # as well as clean simulator state, with its own observation normalizer.
    cfg.obs_groups = {"actor": ("actor",), "critic": ("critic", "actor")}
    cfg.algorithm.class_name = "thing_learns_to_walk.common.ppo:DiagnosticPPO"
    return cfg
