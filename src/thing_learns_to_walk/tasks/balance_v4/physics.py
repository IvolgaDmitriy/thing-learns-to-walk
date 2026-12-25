# SPDX-License-Identifier: MIT
"""Bounded training wrenches. The policy never controls the support."""

import torch
from mjlab.utils.lab_api.math import quat_apply

from ..balance import mdp
from ..baseline.mdp import walking_frame_quat
from .curriculum import FREE, MOVE, assistance, practice, training


def stance_up(env):
    quat = walking_frame_quat(env)
    up = torch.zeros_like(quat[:, 1:])
    up[:, 2] = 1
    return quat_apply(quat, up)


def _limit(vector, maximum):
    return vector * (maximum / vector.norm(dim=-1, keepdim=True).clamp_min(maximum))


def stabilize(env, env_ids):
    term = practice(env)
    scale = assistance(env)
    moving = (term.stage >= MOVE)[:, None]
    ball = env.scene["ball"]
    robot = env.scene["robot"]
    position = ball.data.root_link_pos_w
    velocity = ball.data.root_link_lin_vel_w

    def horizontal(xy, maximum):
        parallel = (xy * term.axis).sum(-1, keepdim=True) * term.axis
        force = torch.zeros_like(position)
        force[:, :2] = scale * _limit(torch.where(moving, xy - parallel, xy), maximum)
        return force

    displacement = position[:, :2] - env.scene.env_origins[:, :2]
    ball_force = horizontal(-400 * displacement - 20 * velocity[:, :2], 4.0)
    # Always dissipative, including during translation. Never drive the roll.
    ball_torque = scale * _limit(-0.2 * ball.data.root_link_ang_vel_w, 0.12)
    ball.write_external_wrench_to_sim(ball_force[:, None], ball_torque[:, None])

    offset = mdp.com_offset(env)
    relative = robot.data.root_com_lin_vel_w - velocity
    force = horizontal(-65 * offset[:, :2] - 6 * relative[:, :2], 2.0)
    up = stance_up(env)
    torque = torch.zeros_like(up)
    torque[:, :2] = 1.5 * torch.stack((up[:, 1], -up[:, 0]), dim=-1) - 0.06 * robot.data.root_link_ang_vel_w[:, :2]
    # MuJoCo applies the wrench at the palm CoM. Shift the centring force
    # to the whole hand CoM so it does not add a tipping moment.
    arm = position + offset - robot.data.root_com_pos_w
    torque = scale * _limit(torque, 0.25) + torch.cross(arm, force, dim=-1)
    robot.write_external_wrench_to_sim(force[:, None], torque[:, None], body_ids=[0])


def push(env, env_ids):
    """Disturb the palm only after unassisted straight rolling has been learned."""
    if not training(env):
        return
    term = practice(env)
    ids = env_ids[(term.stage[env_ids] > FREE) & (term.steps[env_ids] * env.step_dt >= 1.5)]
    if not len(ids):
        return
    robot = env.scene["robot"]
    velocity = robot.data.root_link_vel_w[ids]
    velocity[:, :2] += torch.empty_like(velocity[:, :2]).uniform_(-0.035, 0.035)
    robot.write_root_link_velocity_to_sim(velocity, env_ids=ids)
