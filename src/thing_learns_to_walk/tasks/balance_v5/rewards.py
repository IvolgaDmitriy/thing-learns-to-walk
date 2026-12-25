# SPDX-License-Identifier: MIT
"""Reward purposeful fingertip recovery and penalize unrequested turns."""

import torch

from ..balance_v3.rewards import FingerCycles
from ..balance_v4.curriculum import practice


def heading_drift(env):
    term = practice(env)
    term.measure()
    return 1 - torch.exp(-(term.heading_error / 0.25).square())


class ForwardReturns(FingerCycles):
    """Shape the first unloaded reach, then pay for alternating support while rolling."""

    def __call__(self, env, asset_cfg, offset):
        direction, speed, supported, airborne, recent, recovery = self.update(env, asset_cfg, offset)
        term = practice(env)
        signed, _, stable = term.measure()
        forward = direction[:, 0].clamp_min(0)
        swing = airborne & self.armed & ~recent & (self.air <= 0.30)
        reach = (swing * (recovery / 0.006).clamp(0, 1)).amax(-1)
        progress = (signed / (speed.clamp_min(0.01) * env.step_dt)).clamp(0, 1)
        aligned = term.heading_error <= term.cfg.max_heading_error
        return forward * supported * stable * aligned * (0.25 * reach + self.alternating * progress)
