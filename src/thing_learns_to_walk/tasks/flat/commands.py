# SPDX-License-Identifier: MIT
"""Bidirectional Baseline command ranges with pure motions and exact stops."""

from dataclasses import dataclass

import torch

from thing_learns_to_walk.tasks.baseline.mdp import HandVelocityCommand, HandVelocityCommandCfg


class FlatVelocityCommand(HandVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.metrics["bidirectional_fraction"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["full_mixture_fraction"] = torch.zeros(self.num_envs, device=self.device)

    def _ramp_fraction(self, start, duration):
        step = self._env.common_step_counter
        if step < start:
            return 0.0
        if not duration:
            return 1.0
        return min(1.0, (step - start) / duration)

    @property
    def full_mixture_fraction(self):
        return self._ramp_fraction(self.cfg.bootstrap_steps + self.cfg.mixed_ramp_steps, self.cfg.bootstrap_ramp_steps)

    @property
    def bidirectional_fraction(self):
        if self.cfg.mixed_ramp_steps:
            return self._ramp_fraction(self.cfg.bootstrap_steps, self.cfg.mixed_ramp_steps)
        return self.full_mixture_fraction

    def _resample_command(self, env_ids):
        if self.cfg.fixed_command is not None:
            return super()._resample_command(env_ids)
        ids = env_ids[~self._held[env_ids]]
        before, after = self._sample_paper, self._sample_bidirectional
        fraction = self.full_mixture_fraction
        if self.cfg.mixed_ramp_steps:
            if self._env.common_step_counter < self.cfg.bootstrap_steps + self.cfg.mixed_ramp_steps:
                after = self._sample_mixed
                fraction = self.bidirectional_fraction
            else:
                before = self._sample_mixed
        if fraction >= 1:
            self._command[ids] = after(len(ids))
        elif fraction <= 0:
            self._command[ids] = before(len(ids))
        else:
            take_after = torch.rand(len(ids), device=self.device) < fraction
            after_ids, before_ids = ids[take_after], ids[~take_after]
            self._command[after_ids] = after(len(after_ids))
            self._command[before_ids] = before(len(before_ids))
        self._update_command(env_ids)

    def _sample_paper(self, count):
        # The bootstrap uses Baseline's independent component distribution.
        values = torch.rand(count, 3, device=self.device)
        values[:, 0] *= self.cfg.limits[0]
        values[:, 1:] = (2 * values[:, 1:] - 1) * values.new_tensor(self.cfg.limits[1:])
        if self._env.common_step_counter < 18_000:
            values[:, 2] = 0
        return self._limit_speed(values)

    def _sample_bidirectional(self, count):
        values = (2 * torch.rand(count, 3, device=self.device) - 1) * torch.tensor(self.cfg.limits, device=self.device)
        modes = torch.randint(4, (count,), device=self.device)
        if self._env.common_step_counter < 18_000:
            modes[modes == 3] = 0
            values[:, 2] = 0
        values[modes == 1, 1:] = 0
        values[modes == 2, 0] = 0
        values[modes == 2, 2] = 0
        values[modes == 3, :2] = 0
        self._limit_speed(values)
        values[torch.rand(count, device=self.device) < self.cfg.stand_fraction] = 0
        return values

    def _sample_mixed(self, count):
        values = (2 * torch.rand(count, 3, device=self.device) - 1) * torch.tensor(self.cfg.limits, device=self.device)
        if self._env.common_step_counter < 18_000:
            values[:, 2] = 0
        return self._limit_speed(values)

    def _limit_speed(self, values):
        speed = values[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-9)
        values[:, :2] *= (self.cfg.max_linear_speed / speed).clamp(max=1)
        return values

    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["bidirectional_fraction"].fill_(self.bidirectional_fraction)
        self.metrics["full_mixture_fraction"].fill_(self.full_mixture_fraction)


@dataclass(kw_only=True)
class FlatVelocityCommandCfg(HandVelocityCommandCfg):
    stand_fraction: float = 0.15
    bootstrap_steps: int = 0
    """Sample the Baseline distribution until this policy-step counter."""
    mixed_ramp_steps: int = 0
    """Optionally blend into mixed bidirectional commands before introducing pure modes and stops."""
    bootstrap_ramp_steps: int = 0
    """Blend into the full Flat mixture after the bootstrap and optional mixed-command ramp."""

    def validate(self):
        super().validate()
        if self.bootstrap_steps < 0 or self.mixed_ramp_steps < 0 or self.bootstrap_ramp_steps < 0:
            raise ValueError("Command bootstrap and ramp steps must be nonnegative")

    def build(self, env):
        self.validate()
        return FlatVelocityCommand(self, env)
