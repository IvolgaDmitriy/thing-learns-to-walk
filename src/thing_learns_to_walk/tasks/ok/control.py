# SPDX-License-Identifier: MIT
"""Release the middle finger using reference time, encoders and IMU only."""

import math
from dataclasses import dataclass
from typing import ClassVar

import torch

from thing_learns_to_walk.tasks.dance.control import DancePositionAction, DancePositionActionCfg

from . import mdp


@dataclass(kw_only=True)
class OkPositionActionCfg(DancePositionActionCfg):
    action_mapping: ClassVar[str] = "bounded_accumulated_tanh_fist_kinematic_v2"
    flex_tolerance: float = 0.10
    abduction_tolerance: float = 0.10
    upright_angle_deg: float = 10.0
    maximum_angular_speed: float = 0.6
    earliest_release_s: float = 3.56
    ready_duration_s: float = 0.3
    release_duration_s: float = 0.5
    reset_release_phase: float = 0.4

    def build(self, env):
        return OkPositionAction(self, env)


class MiddleFingerGuard:
    """Project accumulated targets, retaining their original per-step rate cap."""

    def __init__(self, cfg, num_envs, device, dt):
        positive = (
            cfg.flex_tolerance,
            cfg.abduction_tolerance,
            cfg.ready_duration_s,
            cfg.release_duration_s,
            cfg.maximum_angular_speed,
        )
        if any(not math.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Fist guard tolerances, durations and speed thresholds must be positive and finite")
        if not 0 < cfg.reset_release_phase <= 1:
            raise ValueError("Fist reset release phase must lie in (0, 1]")
        self.cfg, self.dt = cfg, dt
        self.required_ticks = math.ceil(cfg.ready_duration_s / dt)
        self.ready_ticks = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.released = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.release_fraction = torch.zeros(num_envs, device=device)
        self.flex_ids = torch.tensor([0, 2, 3], device=device)

    def reset(self, env_ids, released=False):
        ids = slice(None) if env_ids is None else env_ids
        self.ready_ticks[ids] = 0
        self.released[ids] = released
        self.release_fraction[ids] = self.released[ids].float()

    def update(self, ready):
        self.ready_ticks[:] = torch.where(ready, self.ready_ticks + 1, 0).clamp_max(self.required_ticks)
        self.released |= self.ready_ticks >= self.required_ticks
        self.release_fraction[:] = (
            self.release_fraction + self.released.float() * self.dt / self.cfg.release_duration_s
        ).clamp_max(1)

    def project(self, desired, previous, limits):
        targets = desired.reshape(-1, 5, 4)
        common = targets[:, [1, 3, 4]][:, :, self.flex_ids].median(dim=1).values
        lower = desired[:, 8:12].clone()
        upper = lower.clone()
        lower[:, self.flex_ids] = common - self.cfg.flex_tolerance
        upper[:, self.flex_ids] = common + self.cfg.flex_tolerance
        lower[:, 1] = -self.cfg.abduction_tolerance
        upper[:, 1] = self.cfg.abduction_tolerance
        fraction = self.release_fraction[:, None]
        lower = torch.lerp(lower, limits[:, 8:12, 0], fraction)
        upper = torch.lerp(upper, limits[:, 8:12, 1], fraction)
        projected = desired.clone()
        projected[:, 8:12] = desired[:, 8:12].clamp(lower, upper)
        # A newly engaged constraint cannot jump the target or bypass the drive.
        increment = self.cfg.scale * math.tanh(1)
        projected = previous + (projected - previous).clamp(-increment, increment)
        return projected.clamp(limits[..., 0], limits[..., 1])

    def state(self):
        return torch.stack(
            (self.ready_ticks.float() / self.required_ticks, self.released.float(), self.release_fraction), dim=-1
        )


class OkPositionAction(DancePositionAction):
    def __init__(self, cfg, env):
        if not math.isfinite(cfg.earliest_release_s) or cfg.earliest_release_s < 0:
            raise ValueError("The earliest release time must be finite and nonnegative")
        if not math.isfinite(cfg.upright_angle_deg) or not 0 < cfg.upright_angle_deg < 90:
            raise ValueError("The upright angle must lie in (0, 90) degrees")
        super().__init__(cfg, env)
        names = [self._entity.joint_names[i] for i in self._target_ids]
        expected = [f"right_finger{finger}_joint{joint}" for finger in range(1, 6) for joint in range(1, 5)]
        if names != expected:
            raise ValueError("Fist guard requires the canonical five-finger joint ordering")
        self.guard = MiddleFingerGuard(cfg, env.num_envs, env.device, env.step_dt)

    def ready_to_release(self):
        command = self._env.command_manager.get_term("motion")
        joints = command.robot_joint_pos.reshape(-1, 5, 4)
        minimum = joints.new_tensor([0.8, 1.0, 0.3])
        fist = (joints[:, 1:, self.guard.flex_ids] > minimum).all(dim=-1).all(dim=-1)
        fist &= joints[:, 0, 1] < -0.6
        return (
            fist
            & (command.time_steps * self._env.step_dt >= self.cfg.earliest_release_s)
            & (mdp.tilt_error(self._env, final=True) < math.radians(self.cfg.upright_angle_deg))
            & (command.robot.data.root_link_ang_vel_b.norm(dim=-1) < self.cfg.maximum_angular_speed)
        )

    def process_actions(self, actions):
        previous = self.target.clone()
        self._raw_actions[:] = actions.clamp(-1, 1)
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        desired = (previous + self.cfg.scale * torch.tanh(self._raw_actions)).clamp(limits[..., 0], limits[..., 1])
        self.guard.update(self.ready_to_release())
        self.target[:] = self.guard.project(desired, previous, limits)
        self._processed_actions[:] = self.target
        self._env.command_manager.get_term("motion").prepare_physics_step()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        command = self._env.command_manager.get_term("motion")
        ids = slice(None) if env_ids is None else env_ids
        # Native reference resets may deliberately start after the gesture begins.
        # During an episode this phase test never unlocks the guard.
        self.guard.reset(ids, command.phase[ids] >= self.cfg.reset_release_phase)


def middle_guard_state(env):
    """Expose dwell/latch/blend to the critic; actor keeps its existing inputs."""
    return env.action_manager.get_term("joint_pos").guard.state()
