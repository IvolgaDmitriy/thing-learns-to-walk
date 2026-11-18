# SPDX-License-Identifier: MIT
"""Refined tracking, stopping and motor effort rewards for Thumb."""

import numpy as np
import torch
from mjlab.managers import RewardTermCfg


def stand_motion_cost(env):
    """Settle joints on an exact stop command without imposing a fixed posture."""
    stopped = env.command_manager.get_command("twist").abs().amax(-1) <= 1e-6
    return env.scene["robot"].data.joint_vel.square().mean(-1) * stopped


class NormalizedEffortCost:
    """Price each actuator's load relative to its own unchanged XML effort cap."""

    def __init__(self, cfg, env):
        ids = env.scene["robot"].data.indexing.ctrl_ids.cpu().numpy()
        model = env.sim.mj_model
        caps = np.abs(model.actuator_forcerange[ids]).max(axis=-1)
        if not model.actuator_forcelimited[ids].all() or not np.isfinite(caps).all() or not (caps > 0).all():
            raise ValueError("Normalized effort needs finite positive actuator force limits")
        self.caps = torch.tensor(caps, device=env.device, dtype=torch.float32)

    def reset(self, env_ids=None):
        pass

    def __call__(self, env):
        return (env.scene["robot"].data.actuator_force / self.caps).square().sum(-1)


def apply_refined_rewards(cfg, *, stand_motion_weight):
    for key in ("track_xy", "track_yaw"):
        cfg.rewards[key].params["kernel"] = "pseudo_huber"
    cfg.rewards["track_yaw"].params["angular_width"] = 0.15
    cfg.rewards["lift"].params["hold_steps"] = 24000  # Iteration 1000 * 24, not 5000.
    cfg.rewards["stand_motion"] = RewardTermCfg(func=stand_motion_cost, weight=stand_motion_weight)
    cfg.rewards["normalized_effort"] = RewardTermCfg(func=NormalizedEffortCost, weight=-0.02)
