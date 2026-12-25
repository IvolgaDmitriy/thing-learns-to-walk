# SPDX-License-Identifier: MIT
"""Balance and track velocity with respect to the floor, in the hand's heading frame."""

import torch

from ..baseline.mdp import walking_heading, walking_velocity
from .ball import RADIUS


def com_offset(env):
    robot = env.scene["robot"]
    return env.sim.data.subtree_com[:, robot.indexing.root_body_id] - env.scene["ball"].data.root_link_pos_w


def _heading_frame(env, vectors):
    yaw = walking_heading(env)
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    x, y, z = vectors.unbind(-1)
    return torch.stack((c * x + s * y, -s * x + c * y, z), dim=-1)


def ball_state(env):
    """Critic-only kinematics. Heading removes world yaw but preserves vertical offsets."""
    ball = env.scene["ball"].data
    palm = env.scene["robot"].data
    vectors = torch.stack(
        (com_offset(env), palm.root_link_lin_vel_w, ball.root_link_lin_vel_w, ball.root_link_ang_vel_w), dim=1
    )
    return _heading_frame(env, vectors).flatten(1)


def ball_dynamics(env):
    """Privileged ball mass and sliding friction at the floor for each world."""
    ball = env.scene["ball"]
    body = ball.indexing.root_body_id
    surface = ball.indexing.geom_ids[ball.find_geoms("surface")[0][0]]
    mass = env.sim.model.body_mass[:, body].expand(env.num_envs)
    friction = env.sim.model.geom_friction[:, surface, 0].expand(env.num_envs)
    return torch.stack((mass, friction), dim=-1)


def lateral_offset(env):
    return com_offset(env)[:, :2].norm(dim=-1)


def loaded_tips(env):
    return (env.scene["finger_contact"].data.force.norm(dim=-1) >= 0.15).float().sum(-1)


def floor_slip(env):
    """Horizontal speed at the bottom of the ball, v + omega cross (0,0,-r)."""
    ball = env.scene["ball"].data
    wx, wy = ball.root_link_ang_vel_w[:, :2].unbind(-1)
    return (ball.root_link_lin_vel_w[:, :2] + RADIUS * torch.stack((-wy, wx), dim=-1)).norm(dim=-1)


def ball_velocity(env):
    return _heading_frame(env, env.scene["ball"].data.root_link_lin_vel_w[:, None])[:, 0, :2]


def ball_error(env):
    return (ball_velocity(env) - env.command_manager.get_command("twist")[:, :2]).norm(dim=-1)


def centered(env):
    return torch.exp(-((lateral_offset(env) / 0.025).square()))


def support(env):
    # Three loaded tips earn full credit, leaving two fingers free to step.
    return (loaded_tips(env) / 3).clamp(max=1)


def track_velocity(env):
    target = env.command_manager.get_command("twist")
    error = walking_velocity(env) - target
    hand = torch.exp(-error[:, :2].square().sum(-1) / 0.07**2)
    ball = torch.exp(-ball_error(env).square() / 0.045**2)
    yaw = torch.exp(-error[:, 2].square() / 0.22**2)
    # A hand leaving the ball or flicking it away cannot collect tracking reward.
    valid = (loaded_tips(env) > 0) & ~env.reset_terminated
    return valid * (0.35 * hand + 0.5 * ball + 0.15 * yaw)


def lost_support(env):
    offset = com_offset(env)
    airborne = env.scene["finger_contact"].data.current_air_time.amin(-1) > 0.10
    ground = env.scene["hand_ground"].data.found.any(-1)
    return ground | airborne | (offset[:, :2].norm(dim=-1) > 0.065) | (offset[:, 2] < RADIUS + 0.020)
