# SPDX-License-Identifier: MIT
"""Command-relative rolling and finger recovery on a moving support surface."""

import torch

from ..balance import mdp
from ..baseline.locomotion import footprint_cost, tip_kinematics
from ..baseline.mdp import walking_heading, walking_velocity


def _translation(env):
    command = env.command_manager.get_command("twist")[:, :2]
    speed = command.norm(dim=-1)
    return command / speed[:, None].clamp_min(1e-8), speed


def _world_direction(env, direction):
    yaw = walking_heading(env)
    c, s = yaw.cos(), yaw.sin()
    x, y = direction.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), -1)


def _strength(env):
    """Reach full reward strength a quarter of the way through the speed ramp."""
    cfg = env.cfg.commands["twist"]
    if cfg.fixed_command is not None:
        return 1.0
    return min(1.0, max(0.0, (env.common_step_counter - cfg.stand_steps) / max(1, cfg.roll_ramp_steps / 4)))


def ball_progress(env):
    direction, _ = _translation(env)
    return (mdp.ball_velocity(env) * direction).sum(-1)


def footprint(env, asset_cfg, offset, reference):
    cost = footprint_cost(env, asset_cfg, offset, reference)
    _, speed = _translation(env)
    return torch.where(speed > 0, 0.2 * cost, cost)


def track_velocity(env):
    """Preserve the rest task and narrow the velocity kernels for translations."""
    command = env.command_manager.get_command("twist")
    speed = command[:, :2].norm(dim=-1)
    hand_width = torch.where(speed > 0, 0.015 + 0.40 * speed, 0.07)
    ball_width = torch.where(speed > 0, 0.008 + 0.25 * speed, 0.045)
    error = walking_velocity(env) - command
    hand = torch.exp(-error[:, :2].square().sum(-1) / hand_width.square())
    ball = torch.exp(-(mdp.ball_error(env) / ball_width).square())
    yaw = torch.exp(-(error[:, 2] / 0.22).square())
    valid = (mdp.loaded_tips(env) > 0) & ~env.reset_terminated
    return valid * (0.35 * hand + 0.5 * ball + 0.15 * yaw)


class RollingProgress:
    """Signed ball displacement over 200 ms, excluding forward floor slip."""

    def __init__(self, cfg, env):
        self.distance = torch.zeros(round(0.20 / env.step_dt), env.num_envs, device=env.device)
        self.position = torch.zeros(env.num_envs, 2, device=env.device)
        self.command = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.command[ids] = 0
        self.distance[:, ids] = 0

    def __call__(self, env):
        direction, speed = _translation(env)
        command = env.command_manager.get_command("twist")
        position = env.scene["ball"].data.root_link_pos_w[:, :2]
        delta = ((position - self.position) * _world_direction(env, direction)).sum(-1)
        # A sliding ball cannot earn progress just by being pushed across the floor.
        advance = torch.minimum(delta, (delta - env.step_dt * mdp.floor_slip(env)).clamp_min(0))
        valid = (speed > 0) & (mdp.loaded_tips(env) >= 2) & ~env.reset_terminated
        same = valid & (self.command == command).all(-1)
        self.position.copy_(position)
        self.command.copy_(torch.where(valid[:, None], command, 0.0))
        self.distance.mul_(same[None])
        self.distance[env.common_step_counter % len(self.distance)] = torch.where(same, advance, 0.0)
        target = len(self.distance) * env.step_dt * speed.clamp_min(0.01)
        return _strength(env) * (self.distance.sum(0) / target).clamp(-1, 1)


class FingerTransfer:
    """Credit a loaded tip that lifts, returns against travel and accepts load again."""

    def __init__(self, cfg, env):
        self.command = torch.zeros(env.num_envs, 3, device=env.device)
        self.last_tip = torch.zeros(env.num_envs, 5, device=env.device)
        self.last_ball = torch.zeros(env.num_envs, 5, 2, device=env.device)
        self.armed = torch.zeros_like(self.last_tip, dtype=torch.bool)
        self.air = torch.zeros_like(self.last_tip)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.command[ids] = 0
        self.armed[ids] = False
        self.air[ids] = 0

    def __call__(self, env, asset_cfg, offset):
        command = env.command_manager.get_command("twist")
        direction, speed = _translation(env)
        same = (self.command == command).all(-1)
        self.command.copy_(command)
        self.armed &= same[:, None]
        contact = env.scene["finger_contact"].data
        loaded = contact.force.norm(dim=-1) >= 0.15
        airborne = ~contact.found.bool()
        tip, _ = tip_kinematics(env, asset_cfg, offset)
        reach = (tip[:, :, :2] * direction[:, None]).sum(-1)
        ball = env.scene["ball"].data.root_link_pos_w[:, None, :2]
        # At the top of a rolling sphere the surface travels faster than its
        # centre. The stance stroke goes forward and the free return goes back.
        recovery = (self.last_tip - reach - 0.002).clamp(0, 0.008) / 0.008
        travel = ((ball - self.last_ball) * _world_direction(env, direction)[:, None]).sum(-1)
        landed = self.armed & (self.air >= 0.06) & loaded
        score = landed * recovery * (travel / 0.004).clamp(0, 1)
        self.last_tip = torch.where(loaded, reach, self.last_tip)
        self.last_ball = torch.where(loaded[:, :, None], ball, self.last_ball)
        self.armed |= loaded
        self.air.copy_(torch.where(airborne & self.armed, self.air + env.step_dt, 0.0))
        valid = (speed > 0) & (loaded.sum(-1) >= 2) & ~env.reset_terminated
        return _strength(env) * valid * score.sum(-1).clamp_max(1)
