# SPDX-License-Identifier: MIT
"""Require controlled translation in each direction before reducing support."""

import math
from dataclasses import dataclass

import torch

from ..balance_v4 import curriculum as v4
from ..balance_v4.curriculum import MOVE, XY, PracticeCommand, PracticeCommandCfg


class BidirectionalCommand(PracticeCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # One set of credits per world at its current stage. Columns are
        # forward, backward and a regular episode with changing commands.
        self.passed = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.bool)
        self.last_result = self.axis.new_full((self.num_envs, 2), -1.0)
        self.previous_command = torch.zeros_like(self.command)
        self.heading_error = self.time_left.new_zeros(self.num_envs)
        self.peak_error = torch.zeros_like(self.heading_error)

    def reset(self, env_ids):
        self.previous_command[env_ids] = 0
        self.axis[env_ids] = 0
        self.heading_error[env_ids] = 0
        self.peak_error[env_ids] = 0
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if not v4.training(self._env):
            return
        # mjlab redraws the timer at reset, even for held commands. A timer
        # expiry would count as a second command in an otherwise fixed trial.
        if self._has_held_command:
            self.time_left[env_ids[self._held[env_ids]]] = torch.inf
        # Reserve whole episodes for straight trials. Never replace a held
        # command, a stop or a mid-episode change in a mixed trial.
        stage = self.stage[env_ids]
        eligible = (self.command_counter[env_ids] == 0) & ~self._held[env_ids] & (stage >= MOVE)
        moving = self.command[env_ids].ne(0).any(-1)
        straight = (stage < XY) | (torch.rand(len(env_ids), device=self.device) < self.cfg.straight_fraction)
        ids = env_ids[eligible & moving & straight]
        forward, backward = self.passed[ids, :2].float().unbind(-1)
        # With one credit, direct 80% of practice to the missing sign.
        probability = 0.5 + 0.3 * (backward - forward)
        sign = torch.where(torch.rand_like(probability) < probability, 1.0, -1.0)
        limit = self.table[self.stage[ids], 1].clamp_max(0.04)
        self._command[ids, 0] = sign * (0.02 + torch.rand_like(probability) * (limit - 0.02))
        self._command[ids, 1:] = 0
        self.time_left[ids] = self._env.cfg.episode_length_s + 1

    def _progress_frame(self, heading):
        # Keep each zero-turn translation in its original frame. An orbit
        # otherwise looks like forward progress at every step.
        changed = (self.command != self.previous_command).any(-1)
        self.previous_command.copy_(self.command)
        fresh = changed | (self.axis == 0).all(-1)
        self.axis.copy_(torch.where(fresh[:, None], heading, self.axis))
        straight = (self.command[:, :2] != 0).any(-1) & (self.command[:, 2] == 0)
        cross = self.axis[:, 0] * heading[:, 1] - self.axis[:, 1] * heading[:, 0]
        angle = torch.atan2(cross, (self.axis * heading).sum(-1)).abs()
        self.heading_error.copy_(torch.where(straight, angle, 0.0))
        self.peak_error.copy_(torch.maximum(self.peak_error, self.heading_error))
        return torch.where(straight[:, None], self.axis, heading)

    def _next_stage(self, env_ids, stage, promote, demote):
        # The previous command is still live when mjlab computes the curriculum.
        vx, vy, yaw = self.command[env_ids].unbind(-1)
        count = self.command_counter[env_ids]
        straight = (count == 1) & (vy == 0) & (yaw == 0) & (stage >= MOVE) & (self.steps[env_ids] > 0)
        attempts = torch.stack((straight & (vx > 0), straight & (vx < 0)), dim=-1)
        success = promote & (self.peak_error[env_ids] <= self.cfg.max_heading_error)
        self.last_result[env_ids] = torch.where(attempts, success[:, None].float(), self.last_result[env_ids])

        credits = self.passed[env_ids]
        credits[:, :2] |= attempts & success[:, None]
        credits[:, 2] |= (stage >= XY) & (count > 1) & ~self._held[env_ids] & success
        ready = credits[:, :2].all(-1) & ((stage < XY) | credits[:, 2])
        up = torch.where(stage < MOVE, promote, ready)
        self.passed[env_ids] = credits & ~(up | demote)[:, None]
        return super()._next_stage(env_ids, stage, up, demote)


@dataclass(kw_only=True)
class BidirectionalCommandCfg(PracticeCommandCfg):
    command_type = BidirectionalCommand
    straight_fraction: float = 0.4
    max_heading_error: float = 0.35

    def build(self, env):
        if not 0 < self.straight_fraction < 1 or not 0 < self.max_heading_error <= math.pi:
            raise ValueError("Invalid straight trial fraction or heading tolerance")
        return super().build(env)


def curriculum(env, env_ids):
    stats = v4.curriculum(env, env_ids)
    if stats is None:
        return None
    term = v4.practice(env)
    for i, direction in enumerate(("forward", "backward")):
        result = term.last_result[:, i]
        stats[f"{direction}_success"] = (result > 0).sum() / (result >= 0).sum().clamp_min(1)
    return stats
