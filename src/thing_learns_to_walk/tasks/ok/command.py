# SPDX-License-Identifier: MIT
"""Native mjlab motion command with nonperiodic phase and mixed reference resets."""

import math
from dataclasses import dataclass
from typing import Literal

import torch

from thing_learns_to_walk.tasks.dance.command import DanceMotionCommand, DanceMotionCommandCfg

from .motion import mirror_reference, read_reference


class OkMotionCommand(DanceMotionCommand):
    read_reference = staticmethod(read_reference)
    mirror_reference = staticmethod(mirror_reference)

    @property
    def phase(self):
        return self.time_steps.float() / (self.motion.time_step_total - 1)

    @property
    def command(self):
        return torch.cat((self.phase[:, None], (1 - self.phase)[:, None], self.joint_pos, self.joint_vel), dim=-1)

    def _adaptive_sampling(self, env_ids):
        # Native reset writes the sampled reference state exactly once, then
        # preloads the accumulated targets, low-pass filter and delay history.
        if self.cfg.reset_mode == "hold":
            self.time_steps[env_ids] = self.motion.time_step_total - 1
        elif self.cfg.reset_mode == "start":
            self.time_steps[env_ids] = 0
        elif self.cfg.reset_mode == "mixed":
            super()._adaptive_sampling(env_ids)
            choice = torch.rand(len(env_ids), device=self.device)
            self.time_steps[env_ids[choice < self.cfg.start_fraction]] = 0
            self.time_steps[env_ids[choice >= 1 - self.cfg.hold_fraction]] = self.motion.time_step_total - 1
        else:
            raise ValueError(f"Unknown OK reset mode: {self.cfg.reset_mode}")

    def prepare_physics_step(self):
        if self._reference_prepared:
            raise RuntimeError("OK reference was prepared twice without an update")
        self.time_steps[:] = (self.time_steps + 1).clamp_max(self.motion.time_step_total - 1)
        self._reference_prepared = True

    def _update_command(self, env_ids=None):
        self.time_steps[:] = (self.time_steps + self._advance.long()).clamp_max(self.motion.time_step_total - 1)
        if self._pending_forward:
            self._pending_forward = False
            self._env.sim.forward()
        self.update_relative_body_poses()
        if env_ids is None and self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count.lerp_(self._current_bin_failed, self.cfg.adaptive_alpha)
            self._current_bin_failed.zero_()


@dataclass(kw_only=True)
class OkMotionCommandCfg(DanceMotionCommandCfg):
    reset_mode: Literal["mixed", "hold", "start"] = "mixed"

    start_fraction: float = 0.8
    hold_fraction: float = 0.05

    def build(self, env):
        values = (self.start_fraction, self.hold_fraction)
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in values) or sum(values) > 1:
            raise ValueError("Reset fractions must be finite probabilities summing to at most one")
        return OkMotionCommand(self, env)
