# SPDX-License-Identifier: MIT
"""Command tracking without a gait clock or a prescribed finger sequence."""

import torch

from ..balance import mdp
from ..balance.ball import RADIUS
from ..balance_v2.stance import ROOT
from ..baseline.mdp import walking_velocity
from .curriculum import practice
from .physics import stance_up


def posture(env):
    height = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene["ball"].data.root_link_pos_w[:, 2]
    error = (height - (ROOT[2] - RADIUS)) / 0.025
    return torch.exp(-error.square() - 6 * (1 - stance_up(env)[:, 2]))


def tip_clearance(env, asset_cfg):
    # The sites are inside the pads. Allow normal contact and short swings.
    tips = env.scene["robot"].data.site_pos_w[:, asset_cfg.site_ids]
    distance = (tips - env.scene["ball"].data.root_link_pos_w[:, None]).norm(dim=-1)
    gap = (distance - RADIUS - 0.015).clamp_min(0)
    return torch.exp(-(gap / 0.025).square()).mean(-1)


def track(env, body):
    target = env.command_manager.get_command("twist")
    speed = target[:, :2].norm(dim=-1)
    if body == "ball":
        width = torch.where(speed > 0, 0.010 + 0.25 * speed, 0.035)
        score = torch.exp(-(mdp.ball_error(env) / width).square())
    else:
        error = walking_velocity(env) - target
        width = torch.where(speed > 0, 0.018 + 0.4 * speed, 0.055)
        score = 0.75 * torch.exp(-error[:, :2].square().sum(-1) / width.square())
        score += 0.25 * torch.exp(-(error[:, 2] / 0.16).square())
    return score * (mdp.loaded_tips(env) > 0) * ~env.reset_terminated


class RollingProgress:
    """Use actual centre displacement and a short window to tolerate individual strokes."""

    def __init__(self, cfg, env):
        self.command = torch.zeros(env.num_envs, 2, device=env.device)
        self.window = torch.zeros(round(0.20 / env.step_dt), env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.window[:, ids] = 0
        self.command[ids] = 0

    def __call__(self, env):
        term = practice(env)
        signed, speed, supported = term.measure()
        command = term.command[:, :2]
        valid = supported & (speed > 0) & (self.command == command).all(-1)
        self.command.copy_(command)
        self.window.mul_(valid[None])
        self.window[env.common_step_counter % len(self.window)] = signed * valid
        target = len(self.window) * env.step_dt * speed.clamp_min(0.01)
        return (self.window.sum(0) / target).clamp(-1, 1)
