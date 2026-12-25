# SPDX-License-Identifier: MIT
"""Learn balance, then supported translation, then free rolling under broader DR."""

from dataclasses import dataclass

import torch

from ..balance import mdp
from ..baseline.mdp import HandVelocityCommand, HandVelocityCommandCfg, walking_heading

# Each row sets assistance, maximum speed (m/s), maximum yaw rate (rad/s)
# and the fraction of the full mass range. Stages are local to each world.
HOLD = (1.0, 0.5, 0.25, 0.1, 0.03, 0.0)
STRAIGHT = (0.5, 0.25, 0.1, 0.03, 0.0)
MOVE = len(HOLD)
FREE = MOVE + len(STRAIGHT) - 1
XY = FREE + 1
STAGES = (
    *((help_scale, 0.0, 0.0, 0.1) for help_scale in HOLD),
    *((help_scale, 0.02, 0.0, 0.1) for help_scale in STRAIGHT),
    (0.0, 0.02, 0.0, 0.1),
    (0.0, 0.04, 0.0, 0.1),
    (0.0, 0.06, 0.12, 0.1),
    (0.0, 0.10, 0.25, 0.1),
    (0.0, 0.10, 0.25, 0.25),
    (0.0, 0.10, 0.25, 1.0),
)


def training(env):
    return env.cfg.randomization.mode == "curriculum" and env.cfg.commands["twist"].fixed_command is None


class PracticeCommand(HandVelocityCommand):
    """Keep the same command through a trial until multidirectional rolling."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.table = torch.tensor(STAGES, device=self.device)
        self.stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.steps = torch.zeros_like(self.stage)
        # RSL can randomize episode_length_buf at launch. Count real control steps.
        self.travel = torch.zeros(self.num_envs, 3, device=self.device)
        self.history = torch.zeros(round(1 / env.step_dt), self.num_envs, 3, device=self.device)
        self.confirmed = torch.zeros_like(self.travel)
        self.axis = torch.zeros(self.num_envs, 2, device=self.device)
        self.position = env.scene.env_origins[:, :2].clone()
        self.measured_step = -1

    def reset(self, env_ids):
        self.position[env_ids] = self._env.scene.env_origins[env_ids, :2]
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if not training(self._env):
            return
        ids = env_ids[~self._held[env_ids]]
        stage = self.stage[ids]
        _, speed, turn, _ = self.table[stage].unbind(-1)
        # Before yaw is enabled, replace pure rotations with genuine translations.
        sample = self._command[ids]
        stop = (sample == 0).all(-1)
        xy = sample[:, :2]
        norm = xy.norm(dim=-1, keepdim=True)
        sign = torch.where(torch.rand(len(ids), device=self.device) < 0.5, -1.0, 1.0)
        straight = torch.stack((sign, torch.zeros_like(sign)), dim=-1)
        direction = torch.where((stage < XY)[:, None] | (norm == 0), straight, xy / norm.clamp_min(1e-8))
        magnitude = 0.02 + (speed - 0.02) * torch.rand_like(speed)
        magnitude = torch.where((stage < MOVE) | ((turn > 0) & (norm[:, 0] == 0)), 0.0, magnitude)
        sample[:, :2] = direction * magnitude[:, None]
        sample[:, 2] *= turn / self.cfg.limits[2]
        self._command[ids] = torch.where(stop[:, None], 0.0, sample)
        self.time_left[ids] = torch.where(stage < XY, self._env.cfg.episode_length_s + 1, self.time_left[ids])

    def _progress_frame(self, heading):
        if training(self._env):
            # Score straight trials in the same fixed frame as the lateral rail.
            self.axis.copy_(torch.where((self.steps == 0)[:, None], heading, self.axis))
            return torch.where((self.stage < XY)[:, None], self.axis, heading)
        return heading

    def measure(self):
        """Share one measurement between reward and metric, even at zero reward weight."""
        env = self._env
        if self.measured_step == env.common_step_counter:
            return self.measurement
        self.measured_step = env.common_step_counter
        position = env.scene["ball"].data.root_link_pos_w[:, :2]
        delta = position - self.position
        self.position.copy_(position)
        yaw = walking_heading(env)
        heading = self._progress_frame(torch.stack((yaw.cos(), yaw.sin()), dim=-1))
        x, y = delta.unbind(-1)
        c, s = heading.unbind(-1)
        local = torch.stack((x * c + y * s, y * c - x * s), dim=-1)
        speed = self.command[:, :2].norm(dim=-1)
        direction = self.command[:, :2] / speed[:, None].clamp_min(1e-8)
        along = (direction * local).sum(-1)
        across = direction[:, 0] * local[:, 1] - direction[:, 1] * local[:, 0]
        supported = (mdp.loaded_tips(env) >= 2) & ~env.reset_terminated & (mdp.lateral_offset(env) < 0.035)
        # Backtracking always counts. A slipping or unsupported ball cannot earn progress.
        signed = along.clamp_max(0) + (along - mdp.floor_slip(env) * env.step_dt).clamp_min(0) * supported
        self.measurement = signed, speed, supported
        if training(env):
            self.record(signed, across, speed)
        return self.measurement

    def record(self, signed, across, speed):
        self.steps += 1
        self.travel[:, 0] += signed
        self.travel[:, 1] += across
        self.travel[:, 2] += speed * self._env.step_dt
        slot = self.history[self._env.common_step_counter % len(self.history)]
        self.confirmed.copy_(slot)
        slot.copy_(self.travel)

    def _next_stage(self, env_ids, stage, promote, demote):
        return (stage + promote.long() - demote.long()).clamp(0, len(STAGES) - 1)

    def advance(self, env_ids, fallen):
        dt = self._env.step_dt
        elapsed = self.steps[env_ids] * dt
        stage = self.stage[env_ids]
        # Discard the last second of a fall so tipping over cannot unlock a stage.
        distance, drift, target = torch.where(fallen[:, None], self.confirmed[env_ids], self.travel[env_ids]).unbind(-1)
        stable = elapsed >= self.cfg.success_seconds + (fallen & (stage >= MOVE)).float()
        rolling = (target >= 0.06) & (distance >= 0.5 * target) & (drift.abs() <= 0.02 + 0.15 * target)
        promote = stable & ((stage < MOVE) | rolling)
        demote = fallen & (elapsed > 0) & (elapsed < self.cfg.failure_seconds)
        self.stage[env_ids] = self._next_stage(env_ids, stage, promote, demote)
        self.steps[env_ids] = 0
        self.travel[env_ids] = 0
        self.history[:, env_ids] = 0
        self.confirmed[env_ids] = 0


@dataclass(kw_only=True)
class PracticeCommandCfg(HandVelocityCommandCfg):
    command_type = PracticeCommand
    limits: tuple[float, float, float] = (0.10, 0.10, 0.25)
    max_linear_speed: float = 0.10
    success_seconds: float = 6.0
    failure_seconds: float = 1.5

    def build(self, env):
        self.validate()
        if not 0 < self.failure_seconds < self.success_seconds <= env.cfg.episode_length_s:
            raise ValueError("Invalid balance duration thresholds")
        if self.max_linear_speed < STAGES[-1][1] or any(
            a < b for a, b in zip(self.limits, (0.1, 0.1, 0.25), strict=True)
        ):
            raise ValueError("Command limits must cover the final rolling stage")
        return self.command_type(self, env)


def practice(env):
    return env.command_manager.get_term("twist")


def rolling_distance(env):
    return practice(env).measure()[0]


def curriculum(env, env_ids):
    if not training(env):
        return
    term = practice(env)
    term.advance(env_ids, env.termination_manager.terminated[env_ids])
    stage = term.stage
    return {
        "stage": stage.float().mean(),
        "assistance": term.table[stage, 0].mean(),
        "moving_fraction": (stage >= MOVE).float().mean(),
        "free_rolling_fraction": (stage >= FREE).float().mean(),
        "full_dr_fraction": (stage == len(STAGES) - 1).float().mean(),
    }


def assistance(env):
    term = practice(env)
    if not training(env):
        return term.command.new_zeros(env.num_envs, 1)
    return term.table[term.stage, :1]
