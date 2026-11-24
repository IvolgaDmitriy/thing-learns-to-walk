# SPDX-License-Identifier: MIT
"""Hand-specific crawl experiment inspired by https://arxiv.org/abs/2609.17172.

Independent recipe, not a claim of an exact reproduction or hardware calibration.
Geometry, inertias and effort caps remain those of the repository's Hand 2.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np
import torch
from mjlab.actuator.xml_actuator import XmlActuator, XmlActuatorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_mul

from . import mdp
from .robot import CRAB_Q, PALM_DOWN, PAPER_PAYLOAD_MASS, ROOT_HEIGHT, floating_hand_spec
from .scene import add_table

STIFFNESS_SCALE = 18.7
# Lower the two unsupported fingertips with minimum-norm mesh-contact IK.
# Only the middle/ring configurations change; measured static contacts >0.3 N.
FIVE_CONTACT_Q = (
    *CRAB_Q[:8],
    0.918399,
    -0.191347,
    0.913338,
    0.462521,
    0.921479,
    0.171606,
    0.945878,
    0.452923,
    *CRAB_Q[16:],
)


class FilteredPositionActuator(XmlActuator):
    """Factory position-controller approximation, separate from the policy target."""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.filtered = torch.zeros(data.nworld, len(self.target_names), device=device)
        self.initialized = torch.zeros(data.nworld, 1, dtype=torch.bool, device=device)
        self.dt = float(mj_model.opt.timestep)
        self.alpha = 1 - math.exp(-2 * math.pi * self.cfg.cutoff_hz * self.dt)
        self.speed = torch.tensor(
            [2.5 if name.endswith("joint2") else 2.8 for name in self.target_names],
            device=device,
        )

    def compute(self, cmd):
        self.filtered[:] = torch.where(self.initialized, self.filtered, cmd.pos)
        change = self.alpha * (cmd.position_target - self.filtered)
        self.filtered += change.clamp(-self.speed * self.dt, self.speed * self.dt)
        self.initialized[:] = True
        return self.filtered

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.initialized[ids] = False


@dataclass(kw_only=True)
class FilteredPositionActuatorCfg(XmlActuatorCfg):
    cutoff_hz: float = 3.0

    def build(self, entity, target_ids, target_names):
        return FilteredPositionActuator(self, entity, target_ids, target_names)


class IncrementalPositionAction(mdp.BoundedPositionAction):
    """50 Hz bounded increments. Targets accumulate; outputs do not act as torques."""

    def process_actions(self, actions):
        self._raw_actions[:] = actions.clamp(-1, 1)
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        self.target += self.cfg.scale * torch.tanh(self._raw_actions)
        self.target[:] = self.target.clamp(limits[..., 0], limits[..., 1])
        self._processed_actions[:] = self.target


@dataclass(kw_only=True)
class IncrementalPositionActionCfg(mdp.BoundedPositionActionCfg):
    def build(self, env):
        return IncrementalPositionAction(self, env)


@lru_cache(maxsize=8)
def settled_reference(
    stiffness_scale=STIFFNESS_SCALE,
    joint_targets=CRAB_Q,
    initial_root=None,
    hand_side="right",
    payload_mass=PAPER_PAYLOAD_MASS,
    friction=0.88,
):
    """Four-second CPU settle; deterministic reference shared by all environments."""
    spec = floating_hand_spec(stiffness_scale, hand_side, payload_mass, friction)
    add_table(spec)
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model = spec.compile()
    data = mujoco.MjData(model)
    if initial_root is None:
        data.qpos[:3] = (0, 0, ROOT_HEIGHT)
        data.qpos[3:7] = PALM_DOWN if hand_side == "right" else mirror_root((0, 0, 0, *PALM_DOWN))[3:]
    else:
        data.qpos[:7] = initial_root
    data.qpos[7:] = joint_targets
    data.ctrl[:] = joint_targets
    for _ in range(2000):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    root = data.qpos[:7].copy()
    root[:2] = 0
    sites = [model.site(f"right_finger{i}_tip").id for i in range(1, 6)]
    positions = data.site_xpos[sites] - data.qpos[:3]
    # Level nominal stance, with +X toward the four non-thumb distal links.
    bodies = [model.body(f"right_finger{i}_link4").id for i in range(2, 6)]
    forward = data.xpos[bodies].mean(axis=0) - data.qpos[:3]
    heading = math.atan2(forward[1], forward[0])
    q_v = np.array([math.cos(heading / 2), 0, 0, math.sin(heading / 2)])
    inverse = data.qpos[3:7].copy()
    inverse[1:] *= -1
    q_off = np.zeros(4)
    mujoco.mju_mulQuat(q_off, inverse, q_v)
    c, s = math.cos(heading), math.sin(heading)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    forces = np.zeros(5)
    floor = model.geom("table").id
    for i in range(data.ncon):
        contact = data.contact[i]
        if floor not in contact.geom:
            continue
        other = contact.geom[1] if contact.geom[0] == floor else contact.geom[0]
        name = model.geom(other).name
        if name.startswith("right_finger") and ("link4" in name or "tip_sensor" in name):
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, wrench)
            forces[int(name[len("right_finger")]) - 1] += wrench[0]
    return {
        "root": root.tolist(),
        "joint_pos": data.qpos[7:].tolist(),
        "frame_offset": q_off.tolist(),
        "footprint": (positions @ rotation).tolist(),
        "max_joint_error_rad": float(np.max(np.abs(data.qpos[7:] - joint_targets))),
        "normal_force_per_finger_n": forces.tolist(),
    }


def mirror_root(root):
    """Reflect the world and native palm frames across their respective Y axes."""
    x, y, z, w, qx, qy, qz = root
    return (x, -y, z, w, -qx, qy, -qz)


class WarmupVelocityCommand(mdp.HandVelocityCommand):
    """Learn translation first, then expose stops, pure turns and mixed commands."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.cfg.fixed_command is not None:
            return
        ids = env_ids[~self._held[env_ids]]
        maximum = min(self.cfg.max_linear_speed, *self.cfg.limits[:2])
        minimum = min(0.03, maximum)
        if self._env.common_step_counter < 18000:
            mode = torch.randint(3, (len(ids),), device=self.device)
            angle = torch.rand(len(ids), device=self.device) * 2 * math.pi
            sign = torch.randint(2, (len(ids),), device=self.device) * math.pi
            angle = torch.where(mode == 0, sign, angle)
            angle = torch.where(mode == 1, sign + math.pi / 2, angle)
            speed = torch.empty(len(ids), device=self.device).uniform_(minimum, maximum)
            self._command[ids, 0] = speed * angle.cos()
            self._command[ids, 1] = speed * angle.sin()
            self._command[ids, 2] = 0
        else:
            # Retain zero commands, but avoid teaching microscopic motion initially.
            linear = self._command[ids, :2]
            speed = linear.norm(dim=-1, keepdim=True)
            self._command[ids, :2] = linear * (minimum / speed.clamp_min(1e-6)).clamp_min(1)


@dataclass(kw_only=True)
class WarmupVelocityCommandCfg(mdp.HandVelocityCommandCfg):
    def build(self, env):
        self.validate()
        return WarmupVelocityCommand(self, env)


class PaperVelocityCommand(mdp.HandVelocityCommand):
    """Independent published command ranges; yaw is introduced at step 18,000."""

    def _resample_command(self, env_ids):
        if self.cfg.fixed_command is not None:
            return super()._resample_command(env_ids)
        values = torch.rand(len(env_ids), 3, device=self.device)
        values[:, 0] *= self.cfg.limits[0]
        values[:, 1] = (2 * values[:, 1] - 1) * self.cfg.limits[1]
        values[:, 2] = (2 * values[:, 2] - 1) * self.cfg.limits[2]
        if self._env.common_step_counter < 18_000:
            values[:, 2] = 0
        self._command[env_ids] = values
        self._update_command(env_ids)


@dataclass(kw_only=True)
class PaperVelocityCommandCfg(mdp.HandVelocityCommandCfg):
    forward_only: bool = True

    def build(self, env):
        self.validate()
        return PaperVelocityCommand(self, env)


def reset_stance(env, env_ids, joint_noise=0.015, yaw_range=math.pi, reference=None):
    mdp.reset_crab(env, env_ids, joint_noise=0, yaw_range=yaw_range)
    robot = env.scene["robot"]
    q = torch.tensor(reference["joint_pos"], device=env.device).repeat(len(env_ids), 1)
    q += torch.empty_like(q).uniform_(-joint_noise, joint_noise)
    limits = robot.data.joint_pos_limits[env_ids]
    robot.write_joint_state_to_sim(q.clamp(limits[..., 0], limits[..., 1]), torch.zeros_like(q), env_ids=env_ids)


def frame_quat(env, offset):
    q = env.scene["robot"].data.root_link_quat_w
    return quat_mul(q, torch.tensor(offset, device=env.device).expand_as(q))


def tip_kinematics(env, asset_cfg, offset):
    robot = env.scene["robot"].data
    relative = robot.site_pos_w[:, asset_cfg.site_ids] - robot.root_link_pos_w[:, None]
    velocity = robot.site_lin_vel_w[:, asset_cfg.site_ids] - robot.root_link_lin_vel_w[:, None]
    # Derivative in a rotating frame: subtract omega cross r before rotating.
    velocity -= torch.cross(robot.root_link_ang_vel_w[:, None].expand_as(relative), relative, dim=-1)
    q = frame_quat(env, offset)[:, None].expand(-1, 5, -1)
    return quat_apply_inverse(q, relative), quat_apply_inverse(q, velocity)


def footprint_cost(env, asset_cfg, offset, reference):
    position, _ = tip_kinematics(env, asset_cfg, offset)
    delta = position - torch.tensor(reference, device=env.device)
    return (delta.square() * torch.tensor([0.25, 1, 1], device=env.device)).sum((-1, -2))


def lift_anneal_scale(per_env_steps):
    return 10 ** (-min(1, max(0, (per_env_steps - 18000) / 36000)))


class LiftReward:
    """Phase-invariant spectral lift; no gait clock or footfall order in the actor."""

    def __init__(self, cfg, env):
        self.phase = torch.zeros(env.num_envs, device=env.device)
        self.z = torch.zeros(env.num_envs, 5, 2, device=env.device)
        self.contact_seen = torch.zeros(env.num_envs, 5, dtype=torch.bool, device=env.device)
        self.command = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.phase[ids] = 0
        self.z[ids] = 0
        self.contact_seen[ids] = False

    def __call__(self, env, asset_cfg, offset, include_turns=False, dead_speed=0.02):
        command = env.command_manager.get_command("twist")
        changed = (command != self.command).any(-1)
        self.reset(changed)
        self.command[:] = command
        speed = command[:, :2].norm(dim=-1)
        equivalent_speed = torch.maximum(speed, 0.07 * command[:, 2].abs()) if include_turns else speed
        frequency = 1 + 2.5 * ((equivalent_speed - 0.02) / 0.14).clamp(0, 1)
        phase = self.phase + 2 * math.pi * frequency * env.step_dt
        self.contact_seen[phase >= 2 * math.pi] = False
        self.phase[:] = phase.remainder(2 * math.pi)
        contact = env.scene["finger_contact"].data.force.norm(dim=-1) >= 0.15
        self.contact_seen |= contact
        _, velocity = tip_kinematics(env, asset_cfg, offset)
        carrier = torch.stack((self.phase.cos(), -self.phase.sin()), dim=-1)
        alpha = env.step_dt / (env.step_dt + 0.3)
        self.z.lerp_(velocity[:, :, 2, None] * carrier[:, None], alpha)
        amplitude = self.z.norm(dim=-1)
        fraction = ((amplitude - 0.005) / 0.01).clamp(0, 1)
        smoothstep = fraction.square() * (3 - 2 * fraction)
        moving = mdp.moving_command(env) if include_turns else speed >= dead_speed
        gate = (~contact) & self.contact_seen & moving[:, None]
        anneal = lift_anneal_scale(env.common_step_counter)
        return (0.015 * smoothstep * gate).sum(-1) * anneal


def direction_cost(env, asset_cfg, offset, dead_speed=0.02):
    _, velocity = tip_kinematics(env, asset_cfg, offset)
    command = env.command_manager.get_command("twist")[:, :2]
    direction = command / command.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    opposite = -(velocity[:, :, :2] * direction[:, None]).sum(-1)
    airborne = env.scene["finger_contact"].data.force.norm(dim=-1) < 0.15
    return (opposite.clamp_min(0) * airborne).sum(-1) * (command.norm(dim=-1) >= dead_speed)


def tracking_score(squared_normalized_error, kernel="gaussian"):
    if kernel == "gaussian":
        return torch.exp(-squared_normalized_error)
    if kernel == "pseudo_huber":
        # A concave score of velocity: a brief large recoil cannot erase its cost
        # by leaving a bounded Gaussian kernel. Keep a unit score at zero error.
        return 2 - torch.sqrt(1 + squared_normalized_error)
    raise ValueError(f"Unknown tracking kernel: {kernel}")


def tracking(env, angular=False, linear_width=0.10, angular_width=0.225, kernel="gaussian"):
    error = mdp.walking_velocity(env) - env.command_manager.get_command("twist")
    if angular:
        return tracking_score(error[:, 2].square() / angular_width**2, kernel) * float(env.common_step_counter >= 18000)
    return tracking_score(error[:, :2].square().sum(-1) / linear_width**2, kernel)


def non_tip_contact(env):
    return (env.scene["non_tip_contact"].data.found > 0).sum(-1)


def angular_xy_cost(env):
    return env.scene["robot"].data.root_link_ang_vel_w[:, :2].square().sum(-1)


def vertical_cost(env):
    return env.scene["robot"].data.root_link_lin_vel_w[:, 2].square()


def torque_cost(env):
    return env.scene["robot"].data.actuator_force.square().sum(-1)


def acceleration_cost(env):
    return env.scene["robot"].data.joint_acc.square().sum(-1)


def action_rate(env):
    return (env.action_manager.action - env.action_manager.prev_action).square().sum(-1)


def privileged_state(env):
    return torch.cat(
        (
            mdp.privileged_state(env),
            env.scene["robot"].data.actuator_force,
            env.scene["finger_contact"].data.force.flatten(1),
        ),
        dim=-1,
    )


def fallen(env):
    quat = frame_quat(env, env.cfg.stance_frame_offset)
    gravity = torch.zeros(env.num_envs, 3, device=env.device)
    gravity[:, 2] = -1
    gravity = quat_apply_inverse(quat, gravity)
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    pitch = gravity[:, 0].clamp(-1, 1).asin()
    return (roll.abs() > math.radians(35)) | (pitch.abs() > math.radians(30)) | (mdp.palm_contact(env) > 0)
