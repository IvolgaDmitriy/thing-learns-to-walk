# SPDX-License-Identifier: MIT
"""Straight-line stepping practice followed by free rolling."""

from dataclasses import dataclass

import torch

from ..baseline.mdp import HandVelocityCommand, HandVelocityCommandCfg, walking_heading
from ..ok.randomization import POLICY_STEPS_PER_ITERATION as STEPS


class SteppingCommand(HandVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        cfg = self.cfg
        if cfg.fixed_command is not None:
            return
        ids = env_ids[~self._held[env_ids]]
        step = self._env.common_step_counter
        if step < cfg.stand_steps:
            self._command[ids] = 0
        elif step < cfg.free_start_steps:
            # Include stops so the policy can still distinguish a halt from a step.
            sample = torch.rand(len(ids), device=self.device)
            sign = torch.where(sample < (1 + cfg.stand_fraction) / 2, -1.0, 1.0)
            self._command[ids] = 0
            self._command[ids, 0] = sign * cfg.practice_speed * (sample >= cfg.stand_fraction)
        else:
            xy = min(1.0, (step - cfg.free_start_steps) / cfg.roll_ramp_steps)
            yaw = min(1.0, max(0.0, (step - cfg.yaw_start_steps) / cfg.yaw_ramp_steps))
            velocity = self._command[ids, :2]
            direction = velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            self._command[ids, :2] = direction * cfg.practice_speed + velocity * xy * (
                1 - cfg.practice_speed / cfg.max_linear_speed
            )
            self._command[ids, 2] *= yaw


@dataclass(kw_only=True)
class SteppingCommandCfg(HandVelocityCommandCfg):
    limits: tuple[float, float, float] = (0.10, 0.10, 0.25)
    max_linear_speed: float = 0.10
    stand_steps: int = 500 * STEPS
    practice_steps: int = 1000 * STEPS
    practice_speed: float = 0.02
    roll_ramp_steps: int = 1250 * STEPS
    yaw_start_steps: int = 2250 * STEPS
    yaw_ramp_steps: int = 750 * STEPS

    @property
    def free_start_steps(self):
        return self.stand_steps + self.practice_steps

    def guidance(self, step):
        """Keep assistance for half of practice and fade it over the second half."""
        if self.fixed_command is not None or not self.stand_steps <= step < self.free_start_steps:
            return 0.0
        return min(1.0, 2 * (self.free_start_steps - step) / self.practice_steps)

    def build(self, env):
        self.validate()
        if not 0 < self.practice_speed <= self.max_linear_speed <= min(self.limits[:2]):
            raise ValueError("Invalid stepping speed or linear command limits")
        if self.stand_steps < 0 or self.practice_steps < 0 or self.yaw_start_steps < self.free_start_steps:
            raise ValueError("Yaw must start after stance and straight-line practice")
        if min(self.roll_ramp_steps, self.yaw_ramp_steps) <= 0:
            raise ValueError("Command ramps must have positive durations")
        return SteppingCommand(self, env)


def guidance(env):
    if env.cfg.randomization.mode != "curriculum":
        return 0.0
    return env.cfg.commands["twist"].guidance(env.common_step_counter)


def lateral_spring(env, env_ids, stiffness, damping, max_force):
    """Apply a bounded lateral wrench at the ball centre during straight-line practice."""
    ball = env.scene["ball"]
    force = torch.zeros(env.num_envs, 1, 3, device=env.device)
    strength = guidance(env)
    if strength:
        yaw = walking_heading(env)
        lateral = torch.stack((-yaw.sin(), yaw.cos()), -1)
        offset = ball.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        velocity = ball.data.root_link_lin_vel_w[:, :2]
        restoring = -((stiffness * offset + damping * velocity) * lateral).sum(-1)
        term = env.command_manager.get_term("twist")
        straight = (term.command[:, 0] != 0) & (term.command[:, 1:] == 0).all(-1)
        # Step events precede command resampling. Clear the persistent force
        # before the new command takes effect, including transitions to rest.
        active = straight & (term.time_left > env.step_dt)
        magnitude = strength * active * restoring.clamp(-max_force, max_force)
        force[:, 0, :2] = magnitude[:, None] * lateral
    ball.write_external_wrench_to_sim(force, torch.zeros_like(force))
