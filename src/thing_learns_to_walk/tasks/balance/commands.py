# SPDX-License-Identifier: MIT
"""Use the walking joystick and gradually introduce rolling and yaw in training."""

from dataclasses import dataclass

from ..baseline.mdp import HandVelocityCommand, HandVelocityCommandCfg


class BalanceCommand(HandVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.cfg.fixed_command is not None:
            return
        ids = env_ids[~self._held[env_ids]]
        step = self._env.common_step_counter
        xy = min(1.0, max(0.0, (step - self.cfg.stand_steps) / self.cfg.roll_ramp_steps))
        yaw = min(1.0, max(0.0, (step - self.cfg.yaw_start_steps) / self.cfg.yaw_ramp_steps))
        self._command[ids, :2] *= xy
        if self.cfg.min_moving_speed and xy > 0:
            # Keep genuine stops and pure turns. Only remap sampled translations.
            velocity = self._command[ids, :2]
            floor = self.cfg.min_moving_speed
            direction = velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            self._command[ids, :2] = direction * floor + velocity * (1 - floor / self.cfg.max_linear_speed)
        self._command[ids, 2] *= yaw


@dataclass(kw_only=True)
class BalanceCommandCfg(HandVelocityCommandCfg):
    min_moving_speed: float = 0.0
    stand_steps: int = 500 * 24
    roll_ramp_steps: int = 3500 * 24
    yaw_start_steps: int = 2500 * 24
    yaw_ramp_steps: int = 1500 * 24

    def build(self, env):
        self.validate()
        if not 0 <= self.min_moving_speed <= min(self.max_linear_speed, *self.limits[:2]):
            raise ValueError("Invalid minimum translation speed")
        if min(self.stand_steps, self.yaw_start_steps) < 0 or min(self.roll_ramp_steps, self.yaw_ramp_steps) <= 0:
            raise ValueError("Command ramps need nonnegative start steps and positive durations")
        return BalanceCommand(self, env)
