# SPDX-License-Identifier: MIT
"""Independent push and sustained-load pulses, composed before writing the palm wrench."""

import math
from dataclasses import dataclass

import torch


@dataclass(kw_only=True)
class WrenchPulseCfg:
    """World-frame force (N), torque (N m), on-time and subsequent off-time (s)."""

    force_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    torque_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    duration_s: tuple[float, float]
    cooldown_s: tuple[float, float]

    def __post_init__(self):
        for ranges in (self.force_range, self.torque_range):
            if len(ranges) != 3:
                raise ValueError("Wrench ranges must contain three world-frame axes")
            for low, high in ranges:
                if not math.isfinite(low) or not math.isfinite(high) or low > high:
                    raise ValueError("Wrench bounds must be finite and ordered")
        for low, high in (self.duration_s, self.cooldown_s):
            if not 0 < low <= high < math.inf:
                raise ValueError("Pulse durations and cooldowns must be finite and positive")


class _WrenchPulse:
    def __init__(self, cfg, num_envs, device):
        self.cfg = cfg
        self.force_bounds = torch.tensor(cfg.force_range, device=device)
        self.torque_bounds = torch.tensor(cfg.torque_range, device=device)
        self.force = torch.zeros(num_envs, 3, device=device)
        self.torque = torch.zeros_like(self.force)
        self.remaining = torch.zeros(num_envs, device=device)
        self.cooldown = torch.zeros_like(self.remaining)
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.force[ids] = 0
        self.torque[ids] = 0
        self.remaining[ids] = 0
        self.cooldown[ids] = torch.empty_like(self.cooldown[ids]).uniform_(*self.cfg.cooldown_s)

    def step(self, dt, levels=None):
        enabled = torch.ones_like(self.remaining, dtype=torch.bool) if levels is None else levels > 0
        active = self.remaining > 0
        self.remaining[active] -= dt
        expired = active & (self.remaining <= 1e-6)
        self.remaining[expired] = 0
        self.force[expired] = 0
        self.torque[expired] = 0
        self.cooldown[expired] = torch.empty_like(self.cooldown[expired]).uniform_(*self.cfg.cooldown_s)

        # A pulse's off-time starts after expiration; active time never consumes it.
        idle = ~active & enabled
        self.cooldown[idle] -= dt
        trigger = idle & (self.cooldown <= 1e-6)
        self.force[trigger] = self.force_bounds[:, 0] + torch.rand_like(self.force[trigger]) * (
            self.force_bounds[:, 1] - self.force_bounds[:, 0]
        )
        self.torque[trigger] = self.torque_bounds[:, 0] + torch.rand_like(self.torque[trigger]) * (
            self.torque_bounds[:, 1] - self.torque_bounds[:, 0]
        )
        if levels is not None:
            self.force[trigger] *= levels[trigger, None]
            self.torque[trigger] *= levels[trigger, None]
        self.remaining[trigger] = torch.empty_like(self.remaining[trigger]).uniform_(*self.cfg.duration_s)


class PalmDisturbances:
    """mjlab step event: short pushes and held loads use independent per-world clocks.

    Like the load pulses in mjlab_tasks' rollfoot_junior_rew, each sampled wrench
    stays constant until its sampled duration expires, then has a sampled off-time.
    No assistive wrench or motion-tracking dependency is required here.
    """

    def __init__(self, cfg, env):
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        self.body_ids = cfg.params["asset_cfg"].body_ids
        if len(self.body_ids) != 1:
            raise ValueError("Palm disturbances require exactly one selected body")
        self.push = _WrenchPulse(cfg.params["push"], env.num_envs, env.device)
        self.load = _WrenchPulse(cfg.params["load"], env.num_envs, env.device)
        self.applied_force = torch.zeros(env.num_envs, 3, device=env.device)
        self.applied_torque = torch.zeros_like(self.applied_force)

    def __call__(self, env, env_ids, asset_cfg, push, load):
        del env_ids, asset_cfg, push, load  # Resolved once at construction.
        state = getattr(env, "randomization_state", None)
        levels = state.levels * state.cfg.disturbance_scale if state is not None else None
        self.push.step(env.step_dt, levels)
        self.load.step(env.step_dt, levels)
        self.applied_force.copy_(self.push.force + self.load.force)
        self.applied_torque.copy_(self.push.torque + self.load.torque)
        self.asset.write_external_wrench_to_sim(
            self.applied_force[:, None], self.applied_torque[:, None], body_ids=self.body_ids
        )
        log = env.extras.setdefault("log", {})
        log["Disturbances/push_active"] = (self.push.remaining > 0).float().mean()
        log["Disturbances/load_active"] = (self.load.remaining > 0).float().mean()
        log["Disturbances/downward_force_n"] = -self.applied_force[:, 2].mean()

    def reset(self, env_ids=None):
        self.push.reset(env_ids)
        self.load.reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.applied_force[ids] = 0
        self.applied_torque[ids] = 0
        self.asset.write_external_wrench_to_sim(
            self.applied_force[ids, None], self.applied_torque[ids, None], env_ids=env_ids, body_ids=self.body_ids
        )
