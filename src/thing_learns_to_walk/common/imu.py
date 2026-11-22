# SPDX-License-Identifier: MIT
"""Bounded gravity tilt errors expressed as rotations, preserving vector length."""

import math

import torch
from mjlab.utils.lab_api.math import quat_conjugate, quat_from_euler_xyz, quat_mul


def sample_gravity_tilt(env, count, half_width_deg):
    """Uniform roll/pitch errors in V, converted into a palm-frame rotation.

    Each axis is bounded independently. The total tilt can reach sqrt(2) times
    the per-axis bound; independently sampled noise and held bias compose.
    """
    angles = torch.empty(count, 2, device=env.device).uniform_(
        -math.radians(half_width_deg), math.radians(half_width_deg)
    )
    delta = quat_from_euler_xyz(angles[:, 0], angles[:, 1], torch.zeros(count, device=env.device))
    offset = torch.tensor(env.cfg.stance_frame_offset, device=env.device).expand(count, 4)
    return quat_mul(quat_mul(offset, delta), quat_conjugate(offset))
