# SPDX-License-Identifier: MIT
"""Command-relative strokes, unloaded returns and alternating support."""

import torch

from ..balance import mdp
from ..balance_v2.rewards import RollingProgress, _translation
from ..baseline.locomotion import tip_kinematics
from .practice import guidance


def _balance(env):
    # Stop paying for forward acceleration as the hand tips off the sphere.
    centered = ((0.030 - mdp.lateral_offset(env)) / 0.020).clamp(0, 1)
    return centered * (mdp.loaded_tips(env) >= 2) * ~env.reset_terminated


def _rolling_fraction(env, direction, speed):
    forward = (mdp.ball_velocity(env) * direction).sum(-1) - mdp.floor_slip(env)
    return (forward / speed.clamp_min(0.01)).clamp(0, 1)


class SupportedProgress(RollingProgress):
    def __call__(self, env):
        progress = super().__call__(env)
        return torch.where(progress > 0, progress * _balance(env), progress)


class FingerCycles:
    """Track complete load, flight and reload cycles separately for each tip."""

    def __init__(self, cfg, env):
        self.command = torch.zeros(env.num_envs, 2, device=env.device)
        self.reach = torch.zeros(env.num_envs, 5, device=env.device)
        self.armed = torch.zeros_like(self.reach, dtype=torch.bool)
        self.pending = torch.zeros_like(self.armed)
        self.loaded = torch.zeros_like(self.reach)
        self.air = torch.zeros_like(self.reach)
        self.age = torch.full_like(self.reach, 2.0)
        self.recent_count = torch.zeros(env.num_envs, device=env.device)
        self.alternating = torch.zeros_like(self.recent_count)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for state in (
            self.command,
            self.armed,
            self.pending,
            self.loaded,
            self.air,
            self.recent_count,
            self.alternating,
        ):
            state[ids] = 0
        self.age[ids] = 2.0

    def update(self, env, asset_cfg, offset):
        direction, speed = _translation(env)
        command = env.command_manager.get_command("twist")[:, :2]
        same = (command == self.command).all(-1, keepdim=True)
        self.command.copy_(command)
        self.armed &= same
        self.pending &= same
        self.loaded.mul_(same)
        self.air.mul_(same)
        contact = env.scene["finger_contact"].data
        load = contact.force.norm(dim=-1) >= 0.15
        airborne = ~contact.found.bool()
        tip, _ = tip_kinematics(env, asset_cfg, offset)
        reach = (tip[:, :, :2] * direction[:, None]).sum(-1)
        recovery = self.reach - reach

        # A tap cannot re-arm a tip. Require 40 ms of support before and after
        # at least 60 ms of uninterrupted flight, with a 2 mm backward return.
        landed = ~airborne & (self.air >= 0.06) & self.armed
        self.pending |= landed & (recovery >= 0.002)
        self.pending &= ~airborne
        self.armed &= ~landed
        self.air.copy_(torch.where(airborne, self.air + env.step_dt, 0.0))
        self.loaded.copy_(torch.where(load, self.loaded + env.step_dt, 0.0))
        planted = self.loaded >= 0.04
        self.armed |= planted
        self.reach.copy_(torch.where(planted, reach, self.reach))
        supported = _balance(env) * (speed > 0)
        completed = planted & self.pending & (supported[:, None] > 0)
        self.pending &= ~planted

        # Simultaneous landings and repeated taps of a single digit cannot
        # establish alternation. Credits expire even during an otherwise stable stance.
        self.age.copy_(torch.where(same, (self.age + env.step_dt).clamp_max(2.0), 2.0))
        self.age.masked_fill_(completed, 0.0)
        recent = self.age < 1.0
        span = torch.where(recent, self.age, 0.0).amax(-1) - self.age.amin(-1)
        self.recent_count.copy_(recent.sum(-1))
        self.alternating.copy_((span >= 0.06) & (self.recent_count >= 2))
        return direction, speed, supported, airborne, recent, recovery

    def __call__(self, env, asset_cfg, offset):
        direction, speed, supported, airborne, recent, recovery = self.update(env, asset_cfg, offset)
        diversity = self.alternating * (0.6 + 0.4 * (self.recent_count >= 3))

        # During practice give dense feedback on the first recovery. Only a
        # different digit can continue to earn it after one successful return.
        swing = airborne & self.armed & ~recent & (self.air <= 0.30)
        shaping = (swing * (recovery / 0.006).clamp(0, 1)).amax(-1)
        practice = guidance(env)
        rolling = _rolling_fraction(env, direction, speed)
        return supported * (practice * (diversity + 0.30 * shaping) + (1 - practice) * diversity * rolling)


def loaded_stroke(env, asset_cfg, offset):
    """Match the loaded tips' forward stroke in the palm frame to rolling speed."""
    direction, speed = _translation(env)
    _, velocity = tip_kinematics(env, asset_cfg, offset)
    forward = (velocity[:, :, :2] * direction[:, None]).sum(-1)
    load = env.scene["finger_contact"].data.force.norm(dim=-1)
    load = torch.where(load >= 0.15, load, 0.0)
    match = (1 - (forward - speed[:, None]).abs() / speed[:, None].clamp_min(1e-6)).clamp(-1, 1)
    score = (match * load).sum(-1) / load.sum(-1).clamp_min(0.15)
    # Rocking the palm over a stationary ball only helps during initial practice.
    practice = guidance(env)
    gain = practice + (1 - practice) * _rolling_fraction(env, direction, speed)
    return (speed > 0) * _balance(env) * torch.where(score > 0, score * gain, score)


class StaticSupport:
    """Penalize a persistent fixed tripod when the ball is barely advancing."""

    def __init__(self, cfg, env):
        self.elapsed = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.elapsed[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env):
        direction, speed = _translation(env)
        velocity = (mdp.ball_velocity(env) * direction).sum(-1)
        self.elapsed.copy_(torch.where(speed > 0, self.elapsed + env.step_dt, 0.0))
        contact = env.scene["finger_contact"].data
        duration = torch.minimum(contact.current_contact_time, self.elapsed[:, None])
        fixed = ((duration - 0.60) / 0.40).clamp(0, 1)
        tripod = fixed.topk(3, dim=1).values[:, -1]
        slow = (1 - 2 * velocity / speed.clamp_min(0.01)).clamp(0, 1)
        return tripod * slow * ~env.reset_terminated


def cycle_metric(env, quantity):
    return getattr(env.reward_manager.get_term_cfg("finger_cycles").func, quantity)
