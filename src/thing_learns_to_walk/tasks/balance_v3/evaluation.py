# SPDX-License-Identifier: MIT
"""Compare loaded finger returns with the walking evaluator's raw touchdowns."""

import torch

from ..balance.evaluation import BalanceMetrics
from .rewards import FingerCycles


class SteppingMetrics(BalanceMetrics):
    def __init__(self, env):
        super().__init__(env)
        self.tip_sites = None
        if "finger_cycles" in env.cfg.rewards:
            self.cycles = env.reward_manager.get_term_cfg("finger_cycles").func
        else:
            # V4 measures the same returns without rewarding a particular gait.
            self.tip_sites = env.reward_manager.get_term_cfg("tip_clearance").params["asset_cfg"]
            self.cycles = FingerCycles(None, env)
        self.returns = torch.zeros_like(self.cycles.age, dtype=torch.long)
        self.alternating = torch.zeros_like(self.count)

    def update(self, env, active, commands):
        super().update(env, active, commands)
        if self.tip_sites is not None:
            self.cycles.update(env, self.tip_sites, env.cfg.stance_frame_offset)
        self.returns += active[:, None] & (self.cycles.age == 0)
        self.alternating += active * self.cycles.alternating

    def summary(self, ids):
        result = super().summary(ids)
        result["loaded_returns_per_finger_by_env"] = self.returns[ids].tolist()
        result["alternating_support_fraction_by_env"] = [
            value / n if n else None
            for value, n in zip(self.alternating[ids].tolist(), self.count[ids].tolist(), strict=True)
        ]
        return result
