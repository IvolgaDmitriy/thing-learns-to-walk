# SPDX-License-Identifier: MIT
"""Soft rise guidance, flange support and a quiet terminal gesture."""

import math

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from thing_learns_to_walk.tasks.dance import mdp as tracking
from thing_learns_to_walk.tasks.get_up.contact import touching_pair_counts


def contact_loads(env):
    return torch.cat(
        [env.scene[name].data.force.norm(dim=-1) for name in ("flange_fingers", "flange_palm", "flange_mount")], dim=-1
    )


def tilt_error(env, final=False):
    command = tracking.motion(env)
    quat = command.motion.body_quat_w[-1, 0].expand(env.num_envs, -1) if final else command.anchor_quat_w
    target = quat_apply_inverse(quat, command.robot.data.gravity_vec_w)
    cosine = (target * command.robot.data.projected_gravity_b).sum(-1).clamp(-1, 1)
    return torch.acos(cosine)


def orientation_reward(env):
    command = tracking.motion(env)
    # Leave room to find an impulse and brake, then tighten the terminal goal.
    std = torch.where(command.phase < 1 / 3, 0.65, 0.22)
    return torch.exp(-(tilt_error(env) / std).square())


def posture_reward(env):
    command = tracking.motion(env)
    std = torch.where(command.phase < 1 / 3, 0.35, 0.16)
    gain = torch.where(command.phase < 1 / 3, 0.6, 1.0)
    error = (command.robot_joint_pos - command.joint_pos).reshape(env.num_envs, 5, 4)
    # Score each finger separately so errors in one cannot hide among 20 joints.
    return gain * torch.exp(-error.square().mean(-1) / std[:, None].square()).mean(-1)


def fingertip_reward(env):
    command = tracking.motion(env)
    error = tracking.local_tip_error(env).reshape(env.num_envs, 5, 3).square().sum(-1)
    std = torch.where(command.phase < 1 / 3, 0.02, 0.008)
    gain = torch.where(command.phase < 1 / 3, 0.5, 1.0)
    return gain * torch.exp(-error / std[:, None].square()).mean(-1)


def joint_tracking_cost(env):
    command = tracking.motion(env)
    error = (command.robot_joint_pos - command.joint_pos) / 0.35
    gain = torch.where(command.phase < 1 / 3, 0.6, 1.0)
    # Linear tails keep large deviations distinguishable after the bonus vanishes.
    return gain * (torch.sqrt(1 + error.square()) - 1).mean(-1)


def fingertip_tracking_cost(env):
    command = tracking.motion(env)
    error = tracking.local_tip_error(env).reshape(env.num_envs, 5, 3) / 0.02
    gain = torch.where(command.phase < 1 / 3, 0.5, 1.0)
    return gain * (torch.sqrt(1 + error.square().sum(-1)) - 1).mean(-1)


def rise_plane_cost(env):
    # In the authored roll the native palm X axis is the horizontal hinge axis.
    # Its gravity component should match the reference throughout the motion.
    command = tracking.motion(env)
    error = command.robot.data.projected_gravity_b[:, 0] - tracking.reference_gravity(env)[:, 0]
    return error.square()


def sideways_rotation_cost(env):
    command = tracking.motion(env)
    angular = quat_apply_inverse(command.robot_anchor_quat_w, command.robot_anchor_ang_vel_w)
    return angular[:, 1:].square().mean(-1) * (command.phase < 0.4)


def terminal_gesture(env):
    # Do not reward skipping the authored finger sequence to reach its endpoint.
    return standing(env).float() * (tracking.motion(env).phase >= 0.7)


def motion_errors(env):
    command = tracking.motion(env)
    joint = (command.robot_joint_pos - command.joint_pos).reshape(env.num_envs, 5, 4)
    tips = tracking.local_tip_error(env).reshape(env.num_envs, 5, 3)
    side_tilt = torch.asin(command.robot.data.projected_gravity_b[:, 0].abs().clamp_max(1))
    return joint.square().mean(-1).sqrt(), tips.norm(dim=-1), side_tilt


def tracking_metric(env, quantity):
    joint, tips, side = motion_errors(env)
    if quantity == "joint_rmse_rad":
        return joint.square().mean(-1).sqrt()
    if quantity == "local_tip_rmse_m":
        return tips.square().mean(-1).sqrt()
    if quantity == "side_tilt_deg":
        return torch.rad2deg(side)
    raise ValueError(f"Unknown flange tracking metric: {quantity}")


def flange_support(env):
    command = tracking.motion(env)
    loaded = contact_loads(env)[:, -1] > 0.15
    return loaded.float() * torch.exp(-(tilt_error(env, final=True) / 0.25).square()) * (command.phase >= 1 / 3)


def terminal_contact_cost(env):
    # Palm and fingers may push or roll on the table during the rise.
    load = contact_loads(env)[:, :-1]
    return (load > 0.15).float().mean(-1) * (tracking.motion(env).phase > 0.4)


def final_pose_errors(env):
    command = tracking.motion(env)
    joints = command.robot_joint_pos - command.motion.joint_pos[-1]
    height = command.robot_anchor_pos_w[:, 2] - command.motion.body_pos_w[-1, 0, 2] - env.scene.env_origins[:, 2]
    return joints, height


def standing(env):
    command = tracking.motion(env)
    joints, height = final_pose_errors(env)
    loads = contact_loads(env)
    return (
        (tilt_error(env, final=True) < math.radians(12))
        & (joints.abs().amax(-1) < 0.3)
        & (height.abs() < 0.01)
        & (loads[:, -1] > 0.15)
        & (loads[:, :-1].amax(-1) < 0.15)
        & (command.robot_anchor_lin_vel_w.norm(dim=-1) < 0.04)
        & (command.robot_anchor_ang_vel_w.norm(dim=-1) < 0.5)
        & (command.robot_joint_vel.square().mean(-1) < 0.5**2)
    )


def quiet_hold(env):
    command = tracking.motion(env)
    speed = command.robot_joint_vel.square().mean(-1)
    return torch.exp(-speed / 0.3**2) * (command.phase > 0.7) * flange_support(env)


def escaped(env):
    command = tracking.motion(env)
    delta = command.robot_anchor_pos_w - env.scene.env_origins
    return (delta[:, :2].norm(dim=-1) > 0.4) | (delta[:, 2] > 0.4) | (delta[:, 2] < -0.02)


class HeldGesture:
    def __init__(self, cfg, env):
        self.ticks = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        self.ticks[env_ids] = 0

    def __call__(self, env):
        self.ticks[:] = torch.where(standing(env), self.ticks + 1, 0)
        return (self.ticks * env.step_dt >= 0.5).float()


def unintended_finger_contact_cost(env):
    counts = touching_pair_counts(env)
    thumb_index = (env.scene["finger_pairs_2"].data.dist_history < 0).sum(dim=1)
    allowed = tracking.motion(env).phase >= 0.4
    return (counts - thumb_index * allowed[:, None]).float().mean(dim=-1)
