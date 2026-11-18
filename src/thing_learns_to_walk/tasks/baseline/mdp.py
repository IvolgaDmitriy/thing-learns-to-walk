# SPDX-License-Identifier: MIT
"""Commands, bounded actions, resets and hand coordinate frames."""

import math
from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_apply_inverse,
    quat_from_euler_xyz,
    quat_mul,
)


def moving_command(env):
    command = env.command_manager.get_command("twist")
    return (command[:, :2].norm(dim=-1) > 0.002) | (command[:, 2].abs() > 0.02)


def walking_heading(env):
    forward = torch.zeros(env.num_envs, 3, device=env.device)
    forward[:, 2] = -1
    forward = quat_apply(env.scene["robot"].data.root_link_quat_w, forward)
    return torch.atan2(forward[:, 1], forward[:, 0])


def walking_velocity(env):
    robot = env.scene["robot"]
    yaw = walking_heading(env)
    c, s = yaw.cos(), yaw.sin()
    v = robot.data.root_link_lin_vel_w
    forward = torch.zeros(env.num_envs, 3, device=env.device)
    forward[:, 2] = -1
    forward = quat_apply(robot.data.root_link_quat_w, forward)
    derivative = torch.cross(robot.data.root_link_ang_vel_w, forward, dim=-1)
    heading_rate = (forward[:, 0] * derivative[:, 1] - forward[:, 1] * derivative[:, 0]) / forward[:, :2].square().sum(
        -1
    ).clamp_min(0.1)
    return torch.stack(
        (
            c * v[:, 0] + s * v[:, 1],
            -s * v[:, 0] + c * v[:, 1],
            heading_rate,
        ),
        dim=-1,
    )


class HandVelocityCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self._held_command = torch.zeros_like(self._command)
        self._held = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._has_held_command = False
        self._heading_hold = None
        if cfg.heading_hold:
            from .heading import HeadingHold

            self._heading_hold = HeadingHold(
                self.num_envs, self.device, cfg.heading_hold_gain, cfg.heading_hold_max_yaw_rate
            )
        self._gui = None
        self._gui_env = None
        self._readout = None
        self.metrics = {k: torch.zeros(self.num_envs, device=self.device) for k in ("error_xy", "error_yaw")}

    @property
    def command(self):
        return self._command

    @property
    def requested_command(self):
        return torch.where(self._held[:, None], self._held_command, self._command)

    def reset(self, env_ids):
        result = super().reset(env_ids)
        if self._heading_hold is not None:
            # The parent resamples before sim.forward(). Discard any reference
            # captured from stale derived poses; the post-forward compute captures it.
            self._heading_hold.reset(env_ids)
        return result

    def _apply_heading_hold(self, env_ids=None):
        if self._heading_hold is not None and self._has_held_command:
            corrected = self._heading_hold.apply(
                self.requested_command, walking_heading(self._env), self._held, env_ids
            )
            ids = slice(None) if env_ids is None else env_ids
            self._command[ids] = corrected[ids]

    def _resample_command(self, env_ids):
        if self.cfg.fixed_command is not None:
            self._command[env_ids] = self._command.new_tensor(self.cfg.fixed_command)
            self._update_command(env_ids)
            return
        r = torch.rand(len(env_ids), 3, device=self.device) * 2 - 1
        limits = torch.tensor(self.cfg.limits, device=self.device)
        commands = r * limits
        # Practice straight walking, strafing and turns independently as well as
        # mixed commands. Sampling only mixed twists makes standing a local optimum.
        mode = torch.randint(4, (len(env_ids),), device=self.device)
        commands[mode == 0, 1:] = 0
        commands[mode == 1, 0] = 0
        commands[mode == 1, 2] = 0
        commands[mode == 2, :2] = 0
        speed = commands[:, :2].norm(dim=-1, keepdim=True)
        commands[:, :2] *= (self.cfg.max_linear_speed / speed.clamp_min(1e-6)).clamp(max=1)
        self._command[env_ids] = commands
        stand = torch.rand(len(env_ids), device=self.device) < self.cfg.stand_fraction
        self._command[env_ids[stand]] = 0
        self._update_command(env_ids)

    def _update_command(self, env_ids: torch.Tensor | None = None):
        if self._gui is None and not self._has_held_command:
            return
        if self._gui is not None:
            enabled, pads, get_env_idx = self._gui
            idx = get_env_idx() if enabled.value else None
            if self._gui_env is not None and self._gui_env != idx:
                self._held[self._gui_env] = False
                self._command[self._gui_env] = 0
                self.time_left[self._gui_env] = 0
            self._gui_env = idx
            if idx is not None and (env_ids is None or (env_ids == idx).any()):
                left_x, left_y, right_x, _ = pads.value
                self.set_joystick(left_y, right_x, left_x, env_ids=idx)
        ids = self._held.nonzero().flatten() if env_ids is None else env_ids[self._held[env_ids]]
        self._command[ids] = self._held_command[ids]
        self._apply_heading_hold(env_ids)

    def set_command(self, vx, vy=0.0, yaw_rate=0.0, env_ids=None):
        """Hold a palm-heading-frame command, including through episode resets."""
        values = torch.tensor([vx, vy, yaw_rate], device=self.device)
        if not torch.isfinite(values).all():
            raise ValueError("Command velocities must be finite")
        limits = torch.tensor(self.cfg.limits, device=self.device)
        values = values.clamp(-limits, limits)
        speed = values[:2].norm().clamp_min(1e-6)
        values[:2] *= (self.cfg.max_linear_speed / speed).clamp(max=1)
        values = torch.where(values.abs() < 1e-6, torch.zeros_like(values), values)
        ids = slice(None) if env_ids is None else env_ids
        self._held_command[ids] = values
        self._held[ids] = True
        self._has_held_command = True
        self._command[ids] = values
        self.time_left[ids] = float("inf")
        self._apply_heading_hold(env_ids)

    def set_joystick(self, forward, turn, sideways=0.0, env_ids=None):
        """Left Y: forward; left X: right; right X: clockwise, as in Unitree play."""
        self.set_command(
            forward * self.cfg.limits[0],
            -sideways * self.cfg.limits[1],
            -turn * self.cfg.limits[2],
            env_ids,
        )

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        from thing_learns_to_walk.viewer.joystick import JoystickPads

        with server.gui.add_folder(f"{name.capitalize()} joystick"):
            server.gui.add_markdown(
                "**Palm heading frame · vx / vy / yaw rate**\n\n"
                "Left stick: forward/back and sideways. Right stick X: turn. "
                "Commands stay held when you release the stick and through resets. "
                "Reset both sticks to stop.\n\n"
                f"Maximum planar speed: **{self.cfg.max_linear_speed:g} m/s** (including diagonals). "
                f"Maximum yaw rate: **{self.cfg.limits[2]:g} rad/s**.\n\n"
                "Blue/cyan: target/measured linear velocity. Green/light green: target/measured yaw."
            )
            enabled = server.gui.add_checkbox("Manual control", initial_value=True)
            if self._heading_hold is not None:
                server.gui.add_markdown(
                    "**Heading hold enabled:** translation keeps its starting heading. Turning and stopping release it."
                )
            pads = JoystickPads(server, port=getattr(self, "joystick_port", None))
            self._readout = server.gui.add_markdown("Waiting for velocity measurements…")
        self._gui = (enabled, pads, get_env_idx)

    def close_gui(self):
        if self._gui is not None:
            self._gui[1].close()
            self._gui = None
            self._readout = None

    def _debug_vis_impl(self, visualizer):
        import numpy as np

        robot = self._env.scene["robot"]
        forward = torch.zeros(self.num_envs, 3, device=self.device)
        forward[:, 2] = -1
        forward = quat_apply(robot.data.root_link_quat_w, forward)
        yaw = torch.atan2(forward[:, 1], forward[:, 0]).cpu().numpy()
        positions = robot.data.root_link_pos_w.cpu().numpy()
        targets = self.requested_command.cpu().numpy()
        measured = walking_velocity(self._env).cpu().numpy()
        if self._readout is not None and self._gui is not None:
            idx = self._gui[2]()
            target, actual = targets[idx], measured[idx]
            self._readout.content = (
                f"**Target** vx {target[0]:+.3f}, vy {target[1]:+.3f} m/s; yaw {target[2]:+.3f} rad/s\n\n"
                f"**Measured** vx {actual[0]:+.3f}, vy {actual[1]:+.3f} m/s; yaw {actual[2]:+.3f} rad/s"
            )
            if self._heading_hold is not None:
                self._readout.content += f"\n\n**Policy yaw command** {self.command[idx, 2].item():+.3f} rad/s"
        for idx in visualizer.get_env_indices(self.num_envs):
            start = positions[idx] + np.array([0.0, 0.0, 0.07])
            c, s = np.cos(yaw[idx]), np.sin(yaw[idx])
            for velocity, color in (
                (targets[idx], (0.2, 0.3, 1.0, 0.9)),
                (measured[idx], (0.0, 0.9, 1.0, 0.9)),
            ):
                direction = np.array([c * velocity[0] - s * velocity[1], s * velocity[0] + c * velocity[1], 0.0])
                visualizer.add_arrow(start, start + 2 * direction, color=color, width=0.003)
            for velocity, color in (
                (targets[idx], (0.1, 0.6, 0.1, 0.9)),
                (measured[idx], (0.5, 1.0, 0.5, 0.9)),
            ):
                visualizer.add_arrow(
                    start,
                    start + np.array([0.0, 0.0, 0.1 * velocity[2]]),
                    color=color,
                    width=0.003,
                )

    def _update_metrics(self):
        error = walking_velocity(self._env) - self.command
        scale = self._env.step_dt / self.cfg.resampling_time_range[1]
        self.metrics["error_xy"] += error[:, :2].norm(dim=-1) * scale
        self.metrics["error_yaw"] += error[:, 2].abs() * scale


@dataclass(kw_only=True)
class HandVelocityCommandCfg(CommandTermCfg):
    limits: tuple[float, float, float] = (0.025, 0.025, 0.25)
    max_linear_speed: float = 0.025
    stand_fraction: float = 0.1
    fixed_command: tuple[float, float, float] | None = None
    heading_hold: bool = False
    heading_hold_gain: float = 1.0
    heading_hold_max_yaw_rate: float = 0.15

    def build(self, env):
        self.validate()
        return HandVelocityCommand(self, env)

    def validate(self):
        if self.heading_hold and (
            not math.isfinite(self.heading_hold_gain)
            or self.heading_hold_gain <= 0
            or not 0 < self.heading_hold_max_yaw_rate <= self.limits[2]
        ):
            raise ValueError("Heading hold needs a positive gain and a bounded yaw rate")
        if not math.isfinite(self.max_linear_speed) or self.max_linear_speed <= 0:
            raise ValueError("Maximum linear speed must be finite and positive")
        if not all(math.isfinite(v) and v > 0 for v in self.limits):
            raise ValueError("Velocity limits must be finite and positive")
        if not 0 <= self.stand_fraction <= 1:
            raise ValueError("Standing fraction must be between zero and one")
        if self.fixed_command is not None and (
            not all(math.isfinite(v) for v in self.fixed_command)
            or any(abs(v) > limit for v, limit in zip(self.fixed_command, self.limits, strict=True))
            or math.hypot(*self.fixed_command[:2]) > self.max_linear_speed + 1e-8
        ):
            raise ValueError("Fixed command exceeds velocity limits")


class BoundedPositionAction(JointPositionAction):
    """Absolute targets q_0 + scale * action, bounded by physical joint limits."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.target = self._offset.clone()

    def process_actions(self, actions):
        super().process_actions(actions.clamp(-1, 1))
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        desired = self._processed_actions.clamp(limits[..., 0], limits[..., 1])
        self.target[:] = desired
        self._processed_actions[:] = self.target

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.target[env_ids] = self._offset[env_ids]
        self._processed_actions[env_ids] = self.target[env_ids]


@dataclass(kw_only=True)
class BoundedPositionActionCfg(JointPositionActionCfg):
    def build(self, env):
        return BoundedPositionAction(self, env)


def reset_crab(env, env_ids, joint_noise=0.015, yaw_range=3.14159):
    robot = env.scene["robot"]
    state = robot.data.default_root_state[env_ids].clone()
    state[:, :3] += env.scene.env_origins[env_ids]
    yaw = torch.empty(len(env_ids), device=env.device).uniform_(-yaw_range, yaw_range)
    z = torch.zeros_like(yaw)
    # World yaw PRE-multiplies the palm-down rotation (native Z is not world up).
    state[:, 3:7] = quat_mul(quat_from_euler_xyz(z, z, yaw), state[:, 3:7])
    robot.write_root_state_to_sim(state, env_ids=env_ids)
    q = robot.data.default_joint_pos[env_ids].clone()
    q += torch.empty_like(q).uniform_(-joint_noise, joint_noise)
    limits = robot.data.joint_pos_limits[env_ids]
    q = q.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)


def palm_alignment(env):
    normal = torch.zeros(env.num_envs, 3, device=env.device)
    normal[:, 1] = -1 if env.cfg.hand_side == "left" else 1
    return -quat_apply(env.scene["robot"].data.root_link_quat_w, normal)[:, 2]


def height(env):
    return env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def palm_contact(env):
    return (env.scene["palm_contact"].data.found > 0).any(dim=-1).float()


def fallen(env):
    return (palm_alignment(env) < 0.8) | (height(env) < 0.055) | (height(env) > 0.14)


def privileged_state(env):
    """Training-only value inputs; never included in actor observations."""
    robot = env.scene["robot"]
    gravity = torch.zeros(env.num_envs, 3, device=env.device)
    gravity[:, 2] = -1
    gravity = quat_apply_inverse(robot.data.root_link_quat_w, gravity)
    return torch.cat(
        (
            walking_velocity(env),
            gravity,
            height(env)[:, None],
            (env.scene["finger_contact"].data.found > 0).float(),
        ),
        dim=-1,
    )
