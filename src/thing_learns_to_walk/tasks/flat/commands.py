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
        # The optional intermediate ramp ends before the full-mixture ramp starts.
        if self.cfg.mixed_ramp_steps and self.bidirectional_fraction < 1:
            before, after, fraction = self._sample_paper, self._sample_mixed, self.bidirectional_fraction
        else:
            before = self._sample_mixed if self.cfg.mixed_ramp_steps else self._sample_paper
            after, fraction = self._sample_bidirectional, self.full_mixture_fraction

        if 0 < fraction < 1:
            take_after = torch.rand(len(ids), device=self.device) < fraction
            after_ids, before_ids = ids[take_after], ids[~take_after]
            self._command[after_ids] = after(len(after_ids))
            self._command[before_ids] = before(len(before_ids))
        else:
            sample = after if fraction == 1 else before
            self._command[ids] = sample(len(ids))
        self._update_command(env_ids)

    def _sample_components(self, count, *, forward_only=False):
        uniform = torch.rand(count, 3, device=self.device)
        values = 2 * uniform - 1
        if forward_only:
            values[:, 0] = uniform[:, 0]
        values *= values.new_tensor(self.cfg.limits)
        if self._env.common_step_counter < 18_000:
            values[:, 2] = 0
        return values

    def _sample_paper(self, count):
        return self._limit_speed(self._sample_components(count, forward_only=True))

    def _sample_mixed(self, count):
        return self._limit_speed(self._sample_components(count))

    def _sample_bidirectional(self, count):
        values = self._sample_components(count)
        modes = torch.randint(4, (count,), device=self.device)
        if self._env.common_step_counter < 18_000:
            modes[modes == 3] = 0
        values[modes == 1, 1:] = 0
        values[modes == 2, 0] = 0
        values[modes == 2, 2] = 0
        values[modes == 3, :2] = 0
        values[torch.rand(count, device=self.device) < self.cfg.stand_fraction] = 0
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
    bootstrap_steps: int = 36_000
    """Sample the Baseline distribution until this policy-step counter."""
    mixed_ramp_steps: int = 36_000
    """Optionally blend into mixed bidirectional commands before introducing pure modes and stops."""
    bootstrap_ramp_steps: int = 24_000
    """Blend into the full Flat mixture after the bootstrap and optional mixed-command ramp."""

    def validate(self):
        super().validate()
        if self.bootstrap_steps < 0 or self.mixed_ramp_steps < 0 or self.bootstrap_ramp_steps < 0:
            raise ValueError("Command bootstrap and ramp steps must be nonnegative")

    def build(self, env):
        self.validate()
        return FlatVelocityCommand(self, env)
