# SPDX-License-Identifier: MIT
"""Dance observations, imitation terms, and loaded-tripod geometry."""

import torch
from mjlab.tasks.tracking import mdp as tracking
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_error_magnitude

from .motion import SUPPORT_FINGERS, quaternion_error_vector


def motion(env):
    return env.command_manager.get_term("motion")


def action_target(env):
    return env.action_manager.get_term("joint_pos").target - env.scene["robot"].data.default_joint_pos


def anchor_position(env):
    command = motion(env)
    return quat_apply_inverse(command.robot_anchor_quat_w, command.anchor_pos_w - command.robot_anchor_pos_w)


def anchor_orientation(env):
    command = motion(env)
    return quaternion_error_vector(command.robot_anchor_quat_w, command.anchor_quat_w)


def target_tips(env):
    return motion(env).target_tips_in_palm()


def reference_gravity(env):
    """Desired gravity direction from the clip; no measured global pose needed."""
    command = motion(env)
    return quat_apply_inverse(command.anchor_quat_w, command.robot.data.gravity_vec_w)


def local_tip_error(env):
    """Reference FK minus measured FK, each in its own palm frame, in metres.

    These local positions depend only on the reference/measured joint angles.
    World transforms cancel; hardware can compute them with fixed-base FK.
    """
    command = motion(env)
    actual = quat_apply_inverse(
        command.robot_anchor_quat_w[:, None].expand(-1, 5, -1),
        command.robot_tip_pos_w - command.robot_anchor_pos_w[:, None],
    )
    target = quat_apply_inverse(
        command.anchor_quat_w[:, None].expand(-1, 5, -1),
        command.tip_pos_w - command.anchor_pos_w[:, None],
    )
    return (target - actual).flatten(1)


def drive_state(env):
    robot = env.scene["robot"]
    # ctrl still contains the pre-reset value until the next physics substep.
    # The reference reset has already seeded the actual filter state.
    return robot.actuators[0].filtered - robot.data.default_joint_pos


def contact_state(env):
    contact = env.scene["dance_contact"].data
    load = contact.force.norm(dim=-1)
    loaded = (contact.found > 0) & (load > 0.15)
    return loaded, load, contact.pos


def contact_loads(env):
    return contact_state(env)[1]


def center_of_mass(env):
    return env.sim.data.subtree_com[:, env.scene["robot"].indexing.root_body_id]


def com_margin(env):
    """Signed distance to the actual loaded-contact triangle in world XY."""
    loaded, _, positions = contact_state(env)
    points = positions[:, SUPPORT_FINGERS, :2]
    com = center_of_mass(env)[:, :2]
    edges = torch.roll(points, -1, dims=1) - points
    relative = com[:, None] - points
    a, b = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    cross = edges[:, :, 0] * relative[:, :, 1] - edges[:, :, 1] * relative[:, :, 0]
    distance = cross * area.sign()[:, None] / edges.norm(dim=-1).clamp_min(1e-6)
    valid = loaded[:, SUPPORT_FINGERS].all(-1) & (area.abs() > 1e-7)
    return torch.where(valid, distance.amin(-1), torch.full_like(area, -0.02))


def com_observation(env):
    return com_margin(env)[:, None]


def track_joints(env, std=0.25, velocity=False, gestures_only=False):
    command = motion(env)
    actual = command.robot_joint_vel if velocity else command.robot_joint_pos
    target = command.joint_vel if velocity else command.joint_pos
    error = actual - target
    if gestures_only:
        error = error.reshape(env.num_envs, 5, 4)[:, (1, 3)].flatten(1)
    return torch.exp(-error.square().mean(-1) / std**2)


def track_relative_bodies(env, std, command_name="motion", orientation=False):
    # The phase advances before physics; refresh the alignment with the current
    # robot palm when these relative rewards are evaluated after integration.
    env.command_manager.get_term(command_name).update_relative_body_poses()
    reward = (
        tracking.motion_relative_body_orientation_error_exp
        if orientation
        else tracking.motion_relative_body_position_error_exp
    )
    return reward(env, command_name=command_name, std=std)


def track_tips(env, std=0.012):
    command = motion(env)
    error = (command.robot_tip_pos_w - command.tip_pos_w).square().sum(-1).mean(-1)
    return torch.exp(-error / std**2)


def track_local_tips(env, std=0.012):
    """Track the observable hand shape without compensating for a wrong root pose."""
    error = local_tip_error(env).reshape(env.num_envs, 5, 3).square().sum(-1).mean(-1)
    return torch.exp(-error / std**2)


def quiet_gesture_bases(env, speed_scale=0.2, lookahead=2):
    """Penalize base motion only during an authored hold, away from its edges."""
    command = motion(env)
    joints = (4, 5, 12, 13)
    held = torch.ones(env.num_envs, len(joints), dtype=torch.bool, device=env.device)
    for offset in (-lookahead, 0, lookahead):
        frame = (command.time_steps + offset) % command.motion.time_step_total
        held &= command.motion.joint_vel[frame][:, joints].abs() < 0.05
    velocity = command.robot_joint_vel[:, joints]
    return ((velocity / speed_scale).square() * held).mean(-1)


def support_match(env):
    return (contact_state(env)[0] == motion(env).support_mask).float().mean(-1)


def com_support(env, margin=0.005):
    error = ((margin - com_margin(env)).clamp_min(0) / 0.01).square()
    return torch.exp(-error)


def support_slip(env, speed_scale=0.02):
    command = motion(env)
    loaded, _, positions = contact_state(env)
    robot = command.robot.data
    links = command.distal_ids
    offset = positions - robot.body_link_pos_w[:, links]
    velocity = robot.body_link_lin_vel_w[:, links] + torch.cross(robot.body_link_ang_vel_w[:, links], offset, dim=-1)
    return ((velocity[:, :, :2] / speed_scale).square().sum(-1) * loaded).mean(-1)


def failed_tracking(env, position=0.045, orientation=0.9, tip_error=0.05, grace_seconds=0.3):
    command = motion(env)
    bad = (
        ((command.robot_anchor_pos_w - command.anchor_pos_w).norm(dim=-1) > position)
        | (quat_error_magnitude(command.robot_anchor_quat_w, command.anchor_quat_w) > orientation)
        | ((command.robot_tip_pos_w - command.tip_pos_w).norm(dim=-1).amax(-1) > tip_error)
    )
    return bad & (env.episode_length_buf * env.step_dt > grace_seconds)


def tracking_metric(env, quantity):
    command = motion(env)
    if quantity == "joint_rmse_rad":
        return (command.robot_joint_pos - command.joint_pos).square().mean(-1).sqrt()
    if quantity == "tip_rmse_m":
        return (command.robot_tip_pos_w - command.tip_pos_w).square().sum(-1).mean(-1).sqrt()
    if quantity == "com_margin_m":
        return com_margin(env)
    if quantity == "tripod_loaded":
        return contact_state(env)[0][:, SUPPORT_FINGERS].all(-1).float()
    if quantity == "phase":
        return command.phase
    raise ValueError(f"Unknown dance tracking metric: {quantity}")
