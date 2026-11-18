# SPDX-License-Identifier: MIT
"""Raised nominal pose and stance-relative fall limits."""

import math

import torch
from mjlab.managers import TerminationTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from thing_learns_to_walk.tasks.baseline import mdp
from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg
from thing_learns_to_walk.tasks.baseline.locomotion import frame_quat

RAISED_Q = (
    0.80501844,
    -0.85548642,
    0.01292558,
    0.53381583,
    0.44951084,
    -0.1472796,
    1.03350963,
    0.5850387,
    0.44092644,
    -0.03655405,
    0.99420427,
    0.5539424,
    0.46917227,
    0.25904681,
    0.92536121,
    0.47928155,
    0.89716867,
    0.48495982,
    0.10839126,
    0.4906623,
)
RAISED_ROOT = (
    0.01171487,
    0.00680455,
    0.12,
    0.61237244,
    -0.35355339,
    -0.35355339,
    0.61237244,
)


def stance_relative_fall(env, offset, nominal_height):
    gravity = torch.zeros(env.num_envs, 3, device=env.device)
    gravity[:, 2] = -1
    local = quat_apply_inverse(frame_quat(env, offset), gravity)
    roll = torch.atan2(-local[:, 1], -local[:, 2])
    pitch = torch.asin(local[:, 0].clamp(-1, 1))
    height = mdp.height(env)
    return (
        (roll.abs() > math.radians(35))
        | (pitch.abs() > math.radians(30))
        | (height < nominal_height - 0.04)
        | (height > nominal_height + 0.05)
        | (mdp.palm_contact(env) > 0)
    )


def raised_env_cfg(num_envs=4096, play=False, *, hand_side="right"):
    cfg = baseline_env_cfg(num_envs, play, joint_targets=RAISED_Q, initial_root=RAISED_ROOT, hand_side=hand_side)
    reference = cfg.events["reset"].params["reference"]
    # A deliberately tilted nominal pose needs stance-relative attitude limits.
    cfg.terminations["fallen"] = TerminationTermCfg(
        func=stance_relative_fall,
        params={
            "offset": reference["frame_offset"],
            "nominal_height": reference["root"][2],
        },
    )
    cfg.policy_variant = "raised"
    return cfg
