# SPDX-License-Identifier: MIT
"""The dance motion-file contract and physical left-hand reference conversion.

No files, models or devices are opened at import time. Reference loading happens
when mjlab builds the motion command, after the selected robot exists.
"""

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from thing_learns_to_walk.assets.wuji_hand2.model import load_spec

DEFAULT_MOTION_FILE = "logs/motions/wuji_hand2_dance_stage2.npz"
SUPPORT_FINGERS = (0, 2, 4)
BODY_FIELDS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
JOINT_FIELDS = ("joint_pos", "joint_vel")


def read_reference(path, joint_names, body_names, joint_limits, step_dt):
    """Require an explicit right-hand, named, 50 Hz closed-loop reference."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dance motion file does not exist: {path}. Generate a reference with walk-dance, "
            "or supply --env.commands.motion.motion-file when training / --motion-file when playing."
        )
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "schema_version",
            "hand_side",
            "fps",
            "time_s",
            "joint_names",
            "body_names",
            "joint_limits",
            *JOINT_FIELDS,
            *BODY_FIELDS,
            "tip_pos_w",
            "support_mask",
            "support_finger_indices",
        }
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"Dance reference is missing fields: {', '.join(missing)}")
        if int(archive["schema_version"]) != 1 or str(archive["hand_side"]) != "right":
            raise ValueError("Dance tracking requires a schema-1 right-hand reference")
        if tuple(archive["joint_names"].tolist()) != tuple(joint_names):
            raise ValueError("Dance reference joint names/order differ from the robot")
        if tuple(archive["body_names"].tolist()) != tuple(body_names) or body_names[0] != "right_palm_link":
            raise ValueError("Dance reference body names/order differ from the native hand without payload")
        if not np.allclose(archive["joint_limits"], joint_limits, atol=1e-6, rtol=0):
            raise ValueError("Dance reference joint limits differ from the selected hand")
        fps = float(archive["fps"])
        if not np.isfinite(fps) or not np.isclose(fps * step_dt, 1.0, atol=1e-6, rtol=0):
            raise ValueError("Dance reference FPS must match the policy timestep; implicit resampling is disabled")
        times = archive["time_s"]
        if times.ndim != 1:
            raise ValueError("Dance reference timestamps must be a one-dimensional array")
        frames = len(times)
        if frames < 3 or not np.isfinite(times).all() or not np.allclose(np.diff(times), step_dt, atol=1e-7, rtol=0):
            raise ValueError("Dance reference needs at least three uniformly spaced finite timestamps")
        if not np.isclose(times[0], 0):
            raise ValueError("Dance reference timestamps must start at zero")
        shapes = {
            "joint_pos": (frames, len(joint_names)),
            "joint_vel": (frames, len(joint_names)),
            "body_pos_w": (frames, len(body_names), 3),
            "body_quat_w": (frames, len(body_names), 4),
            "body_lin_vel_w": (frames, len(body_names), 3),
            "body_ang_vel_w": (frames, len(body_names), 3),
            "tip_pos_w": (frames, 5, 3),
            "support_mask": (frames, 5),
        }
        arrays = {}
        for name, shape in shapes.items():
            value = archive[name]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid dance reference field {name}; expected finite {shape}")
            arrays[name] = value.copy()
        if not np.allclose(np.linalg.norm(arrays["body_quat_w"], axis=-1), 1, atol=1e-4, rtol=0):
            raise ValueError("Dance body quaternions must be normalized wxyz values")
        q = arrays["joint_pos"]
        if (q < joint_limits[:, 0] - 1e-6).any() or (q > joint_limits[:, 1] + 1e-6).any():
            raise ValueError("Dance reference exceeds the robot's hard joint limits")
        if tuple(archive["support_finger_indices"].tolist()) != SUPPORT_FINGERS:
            raise ValueError("Dance tracking expects thumb, middle and little as the three supports")
        expected_support = np.isin(np.arange(5), SUPPORT_FINGERS)
        if not np.array_equal(arrays["support_mask"], np.broadcast_to(expected_support, (frames, 5))):
            raise ValueError("This dance task requires the same three support fingers throughout the clip")
        for name in ("joint_pos", "body_pos_w", "tip_pos_w"):
            if not np.allclose(arrays[name][0], arrays[name][-1], atol=1e-5, rtol=0):
                raise ValueError(f"Dance reference must have a closed-loop endpoint: {name}")
        orientation_dot = np.abs((arrays["body_quat_w"][0] * arrays["body_quat_w"][-1]).sum(-1))
        if not np.allclose(orientation_dot, 1, atol=1e-5, rtol=0):
            raise ValueError("Dance reference body orientations do not close at the loop seam")
        joints = arrays["joint_pos"][:-1]
        expected_velocity = (np.roll(joints, -1, axis=0) - np.roll(joints, 1, axis=0)) / (2 * step_dt)
        if not np.allclose(arrays["joint_vel"][:-1], expected_velocity, atol=2e-3, rtol=1e-3):
            raise ValueError("Dance joint velocities disagree with the reference angles and timestep")
    # The generator includes a duplicate endpoint. Drop it so wrapping does not
    # dwell for an extra policy step and the reference period stays exactly 24 s.
    return {name: value[:-1].copy() for name, value in arrays.items()}


def validate_reference_kinematics(arrays, robot, model):
    """Check sampled poses against the actual compiled model, not names alone."""
    data = mujoco.MjData(model)
    indexing = robot.indexing
    free = indexing.free_joint_q_adr.cpu().numpy()
    joints = indexing.joint_q_adr.cpu().numpy()
    bodies = indexing.body_ids.cpu().numpy()
    tip_local = robot.find_sites(tuple(f"right_finger{f}_tip" for f in range(1, 6)), preserve_order=True)[0]
    tips = indexing.site_ids[tip_local].cpu().numpy()
    for frame in np.unique(np.linspace(0, len(arrays["joint_pos"]) - 1, 9, dtype=int)):
        data.qpos[free[:3]] = arrays["body_pos_w"][frame, 0]
        data.qpos[free[3:]] = arrays["body_quat_w"][frame, 0]
        data.qpos[joints] = arrays["joint_pos"][frame]
        mujoco.mj_kinematics(model, data)
        positions_match = np.allclose(data.xpos[bodies], arrays["body_pos_w"][frame], atol=2e-5, rtol=0)
        tips_match = np.allclose(data.site_xpos[tips], arrays["tip_pos_w"][frame], atol=2e-5, rtol=0)
        orientation_dot = np.abs((data.xquat[bodies] * arrays["body_quat_w"][frame]).sum(-1))
        if not positions_match or not tips_match or not np.allclose(orientation_dot, 1, atol=1e-6, rtol=0):
            raise ValueError(
                f"Dance reference kinematics differ from the robot at frame {frame}; "
                "check model geometry, body frames, units and wxyz quaternion convention"
            )


def mirror_reference(arrays, step_dt):
    """Fit the physical left model's body frames, keeping the source right-trained.

    This converts physical reference states only. Raw actor observations are
    converted separately at the frozen-normalizer boundary in hand_adapter.py.
    """
    spec = load_spec("left")
    spec.body("right_palm_link").add_freejoint(name="floating_palm")
    model = spec.compile()
    data = mujoco.MjData(model)
    qadr = [model.joint(f"right_finger{f}_joint{j}").qposadr[0] for f in range(1, 6) for j in range(1, 5)]
    tips = [model.site(f"right_finger{f}_tip").id for f in range(1, 6)]
    positions = np.empty_like(arrays["body_pos_w"])
    quaternions = np.empty_like(arrays["body_quat_w"])
    tip_positions = np.empty_like(arrays["tip_pos_w"])
    for frame, joints in enumerate(arrays["joint_pos"]):
        data.qpos[:3] = arrays["body_pos_w"][frame, 0] * (1, -1, 1)
        data.qpos[3:7] = arrays["body_quat_w"][frame, 0] * (1, -1, 1, -1)
        data.qpos[qadr] = joints
        mujoco.mj_kinematics(model, data)
        positions[frame], quaternions[frame] = data.xpos[1:], data.xquat[1:]
        tip_positions[frame] = data.site_xpos[tips]
    arrays = dict(arrays)
    arrays.update(body_pos_w=positions, body_quat_w=quaternions, tip_pos_w=tip_positions)
    arrays["body_lin_vel_w"] = (np.roll(positions, -1, axis=0) - np.roll(positions, 1, axis=0)) / (2 * step_dt)
    previous = Rotation.from_quat(np.roll(quaternions, 1, axis=0).reshape(-1, 4), scalar_first=True)
    following = Rotation.from_quat(np.roll(quaternions, -1, axis=0).reshape(-1, 4), scalar_first=True)
    arrays["body_ang_vel_w"] = (following * previous.inv()).as_rotvec().reshape(*positions.shape) / (2 * step_dt)
    return arrays


def quaternion_error_vector(actual, target):
    """Principal SO(3) error in the actual palm frame, as an axial vector."""
    import torch
    from mjlab.utils.lab_api.math import quat_inv, quat_mul

    delta = quat_mul(quat_inv(actual), target)
    delta = torch.where(delta[:, :1] < 0, -delta, delta)
    length = delta[:, 1:].norm(dim=-1, keepdim=True)
    scale = 2 * torch.atan2(length, delta[:, :1].clamp_min(0)) / length.clamp_min(1e-8)
    return delta[:, 1:] * scale
