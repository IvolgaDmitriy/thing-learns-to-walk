# SPDX-License-Identifier: MIT
"""Per-episode DR state shared by reset events, observations and palm pulses."""

import torch

from .imu import sample_gravity_tilt


class RandomizationState:
    def __init__(self, env):
        self.env = env
        self.cfg = env.cfg.randomization
        self.origin_step = 0
        self.levels = torch.zeros(env.num_envs, device=env.device)
        self.joint_bias = torch.zeros(env.num_envs, 20, device=env.device)
        self.gravity_bias = torch.zeros(env.num_envs, 3, device=env.device)
        self.gyro_bias = torch.zeros_like(self.gravity_bias)
        self.gravity_bias_quat = torch.zeros(env.num_envs, 4, device=env.device)
        self.gravity_bias_quat[:, 0] = 1
        self.delays = torch.full_like(self.levels, float(env.cfg.nominal_motor_delay_steps))

    @property
    def stage_steps(self):
        return max(0, self.env.common_step_counter - self.origin_step)

    @property
    def level(self):
        return self.cfg.level(self.stage_steps)

    @property
    def imu_enabled(self):
        return self.env.cfg.imu.enabled and self.cfg.mode != "off"

    def imu_amplitude(self, quantity):
        initial, final = getattr(self.env.cfg.imu, quantity)
        return initial + self.level * (final - initial)

    def sample(self, env_ids):
        nominal = torch.rand(len(env_ids), device=self.env.device) < self.cfg.nominal_fraction
        self.levels[env_ids] = self.level * (~nominal).float()
        scale = self.levels[env_ids, None] * self.cfg.bias_scale
        for bias, amplitude in (
            (self.joint_bias, self.cfg.joint_bias),
            (self.gravity_bias, self.cfg.gravity_bias),
            (self.gyro_bias, self.cfg.gyro_bias),
        ):
            bias[env_ids] = torch.empty_like(bias[env_ids]).uniform_(-amplitude, amplitude) * scale
        self.gravity_bias_quat[env_ids] = 0
        self.gravity_bias_quat[env_ids, 0] = 1
        if self.imu_enabled:
            amplitude = self.imu_amplitude("gyro_bias_rad_s")
            self.gyro_bias[env_ids] = torch.empty_like(self.gyro_bias[env_ids]).uniform_(-amplitude, amplitude)
            self.gravity_bias_quat[env_ids] = sample_gravity_tilt(
                self.env, len(env_ids), self.env.cfg.imu.gravity_bias_deg
            )

    def state_dict(self):
        return {"origin_step": self.origin_step}

    def load_state_dict(self, state):
        origin = int(state["origin_step"])
        if origin < 0 or origin > self.env.common_step_counter:
            raise ValueError("Invalid DR curriculum origin in checkpoint")
        self.origin_step = origin


def randomization_state(env):
    if not hasattr(env, "randomization_state"):
        env.cfg.randomization.validate()
        env.cfg.imu.validate()
        env.randomization_state = RandomizationState(env)
    return env.randomization_state


def randomization_curriculum(env, env_ids):
    del env_ids
    state = randomization_state(env)
    return {"level": state.level, "stage_steps": state.stage_steps}


def prepare_randomization(env, env_ids):
    randomization_state(env).sample(env_ids)
