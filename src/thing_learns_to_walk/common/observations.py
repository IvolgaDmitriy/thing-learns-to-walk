# SPDX-License-Identifier: MIT
"""Scheduled white noise and episode bias before the actor history."""

import torch
from mjlab.envs import mdp

from .schedule import randomization_state


def joint_pos_with_bias(env, **kwargs):
    return _corrupt(env, mdp.joint_pos_rel(env, **kwargs), "joint_bias", "joint_noise")


def gravity_with_bias(env, **kwargs):
    return _corrupt(env, mdp.projected_gravity(env, **kwargs), "gravity_bias", "gravity_noise")


def angular_velocity_with_bias(env, **kwargs):
    return _corrupt(env, mdp.base_ang_vel(env, **kwargs), "gyro_bias", "gyro_noise")


def _corrupt(env, value, bias_name, noise_name):
    if not env.cfg.observations["actor"].enable_corruption:
        return value
    state = randomization_state(env)
    scale = state.levels[:, None] * state.cfg.bias_scale
    amplitude = getattr(state.cfg, noise_name)
    return value + getattr(state, bias_name) + torch.empty_like(value).uniform_(-amplitude, amplitude) * scale


# Bias is training corruption, so compatibility describes the underlying signal.
joint_pos_with_bias.nominal_observation = mdp.joint_pos_rel
gravity_with_bias.nominal_observation = mdp.projected_gravity
angular_velocity_with_bias.nominal_observation = mdp.base_ang_vel
