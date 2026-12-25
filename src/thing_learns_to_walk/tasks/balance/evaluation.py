# SPDX-License-Identifier: MIT
"""First-episode ball motion alongside the walking evaluator's palm metrics."""

import math

import torch

from . import mdp


def ball_parameters(env):
    mass, friction = mdp.ball_dynamics(env).unbind(-1)
    return {
        "ball_mass_kg": mass.tolist(),
        "ball_floor_friction": friction.tolist(),
    }


class BalanceMetrics:
    """Count all valid steps, including the first second when balance is most fragile."""

    def __init__(self, env):
        self.peak_offset = mdp.lateral_offset(env)
        self.count = torch.zeros_like(self.peak_offset)
        self.velocity = torch.zeros(env.num_envs, 2, device=env.device)
        self.error = torch.zeros_like(self.count)
        self.slip = torch.zeros_like(self.count)
        self.tips = torch.zeros_like(self.count)

    def update(self, env, active, commands):
        velocity = mdp.ball_velocity(env)
        self.peak_offset = torch.where(
            active, torch.maximum(self.peak_offset, mdp.lateral_offset(env)), self.peak_offset
        )
        self.count += active
        self.velocity += active[:, None] * velocity
        self.error += active * (velocity - commands[:, :2]).norm(dim=-1)
        self.slip += active * mdp.floor_slip(env)
        self.tips += active * mdp.loaded_tips(env)

    def tracking_passed(self, ids, command):
        speed = math.hypot(*command[:2])
        tolerance = 0.6 * speed if speed else 0.015
        return (self.count[ids] > 0) & (self.error[ids] <= tolerance * self.count[ids])

    def summary(self, ids):
        count = self.count[ids]
        scale = count.clamp_min(1)

        def rows(values):
            return [value if n else None for value, n in zip(values.tolist(), count.tolist(), strict=True)]

        return {
            "ball_samples_by_env": count.tolist(),
            "ball_velocity_xy_m_s_by_env": rows(self.velocity[ids] / scale[:, None]),
            "ball_xy_error_m_s_by_env": rows(self.error[ids] / scale),
            "floor_slip_m_s_by_env": rows(self.slip[ids] / scale),
            "loaded_tips_by_env": rows(self.tips[ids] / scale),
            "max_com_offset_m_by_env": rows(self.peak_offset[ids]),
        }
